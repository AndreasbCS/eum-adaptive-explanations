"""Independent task evaluation: leakage, scoring, policy and replay tests."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

import numpy as np

from adaptive_explanations.core.dialogue import Move, Agent, Kind
from adaptive_explanations.core.engine import State
from experiments.iris.iris_benchmark_cases import folds, fit_fold, build_case
from experiments.iris.iris_task_bank import task_bank, decode_presentation, public_knowledge, solve, correct, score
from experiments.iris.iris_task_recipient import KnowledgeRecipient, RecipientParameters, public_checks, parameters
from experiments.iris.iris_task_execution import TaskFactory, execute, TREATMENT_NAMES
from experiments.iris.iris_task_policies import ControlPolicy, estimate, CONTROLS, PRIOR
from experiments.iris.iris_task_evaluation import plan_for, jobs
from experiments.iris.iris_task_analysis import prefix_curves


class IrisTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fold=folds(1)[0];cls.fitted=fit_fold(cls.fold)
        cls.spec,_=build_case(cls.fitted,cls.fold.test[10])
        cls.tasks=task_bank(cls.spec,cls.fitted)
        cls.queries=tuple(t.query for t in cls.tasks)
        cls.factory=TaskFactory(cls.spec,cls.tasks)

    def test_design(self):
        plan=plan_for("full",17,"exact")
        j=jobs(plan)
        self.assertEqual(len(j),50)
        self.assertEqual(sum(len(ids) for f,ids in j),1500)
        self.assertEqual(1500*plan["streams_per_case"]*len(TREATMENT_NAMES),660000)
        for f,ids in j:self.assertFalse(set(f.train)&set(ids))
        self.assertEqual(len(TREATMENT_NAMES),11)

    def test_no_case_answer_access(self):
        u=KnowledgeRecipient(public_checks(self.spec),(1,),RecipientParameters("1","0"))
        self.assertFalse(hasattr(u,"spec"));self.assertFalse(hasattr(u,"tasks"))
        self.assertFalse(any(hasattr(q,"expected") for q in self.queries))
        self.assertTrue(all(v is None for v in u.external_answers(self.queries).values()))
        # Seeing a confirmation alone cannot teach the user its answer.
        task=self.spec.topics[0]
        u.answer(Move(Agent.XA,Kind.CHECK,task.id,task.assessments[0].question))
        self.assertFalse(u.facts)
        # An attribution exposure does not disclose the counterfactual.
        reference=next(text for text,cl in self.spec.claims.items() if cl==task.target_claims)
        u.present(reference)
        self.assertNotIn("cf_probability",u.facts)
        self.assertIsNone(u.external_answers(self.queries)["cf_prediction"])
        self.assertIsNone(u.external_answers(self.queries)["cf_vs_reference"])
        before=dict(u.facts);u.external_answers(self.queries);self.assertEqual(u.facts,before)

    def test_rounded_full_information_identifiability(self):
        for i in self.fold.test:
            spec,_=build_case(self.fitted,i)
            bank=task_bank(spec,self.fitted)
            facts={}
            for text in spec.claims:facts.update(decode_presentation(text))
            k=public_knowledge(facts)
            failing=[t.query.id for t in bank if not correct(t,solve(t.query,k))]
            self.assertEqual(failing,[],f"case {i}")
        self.assertTrue(any(t.query.group=="transfer" for t in self.tasks))

    def test_non_numeric_unsupported_answers(self):
        t=next(t for t in self.tasks if t.query.id=="prediction")
        self.assertFalse(correct(t,"probably"));self.assertFalse(correct(t,None));self.assertFalse(correct(t,"nan"))
        self.assertTrue(correct(t,str(t.expected)))

    def test_paired_knowledge_and_noise_independent_of_tasks(self):
        params=RecipientParameters("7/20","1/10")
        a=KnowledgeRecipient(public_checks(self.spec),(1,2),params)
        b=KnowledgeRecipient(public_checks(self.spec),(1,2),params)
        for p in self.spec.claims:
            a.present(p);b.present(p)
            a.external_answers(self.queries)
        self.assertEqual(a.facts,b.facts)
        for c in self.spec.topics:
            for x in c.assessments:
                q=Move(Agent.XA,Kind.CHECK,c.id,x.question)
                self.assertEqual(a.answer(q),b.answer(q))
        self.assertEqual(a.facts,b.facts)

    def test_non_eum_control_does_not_read_strengths(self):
        e,_=self.factory.create("full")
        c=self.spec.topic_ids[0];e.advance_user(Move(Agent.UA,Kind.OPEN,c))
        for t in CONTROLS:
            policy=ControlPolicy(e,self.spec,t)
            s=e.state
            # Replacing M by a sentinel must not affect chosen action.
            self.assertEqual(policy.select(State(s.D,object(),s.K)),policy.select(s))
        self.assertEqual(estimate(self.spec,e.state.D,"numeric")[c],PRIOR)

    def test_all_treatments_and_deterministic_replay(self):
        key=(17,0,0,10,1)
        for t in TREATMENT_NAMES:
            with self.subTest(treatment=t):
                a=execute(self.factory,t,key,parameters(1),audit=True)
                b=execute(self.factory,t,key,parameters(1))
                self.assertEqual(a["trace_sha256"],b["trace_sha256"])
                self.assertEqual(a["initial_accuracy"],0)
                self.assertEqual(len(a["task_marks"]),len(self.tasks)+1)
                self.assertEqual(a["faithful"],1)
                self.assertEqual(a["events"][-1][0],a["moves"])
                if t in CONTROLS:self.assertIsNone(a["eum_goal_success"])
                if t=="static":self.assertEqual(a["checks"],0)
                if t in ("static","fixed_no_eum"):self.assertIsNone(a["mae"])

    def test_prefix_budget_inclusive_no_success_selection(self):
        events=[[0,0,0,0,0,None,0],[1,20,1,.5,.3,None,.5],[2,20,1,.75,.6,None,.8],[5,30,1,.75,.6,None,.8]]
        c=prefix_curves(events)
        self.assertAlmostEqual(c["moves","accuracy"][1],.5)
        self.assertAlmostEqual(c["moves","accuracy"][80],.75)
        self.assertAlmostEqual(c["xa_words","accuracy"][1],.75)
        self.assertNotIn(("moves","mae"),c)

    def test_llm_public_payload_and_cache(self):
        try:
            from experiments.iris.iris_task_llm import CachedAPI, TranscriptRecipient, public_move, APIBudgetExhausted, schemas
            import pydantic
        except ImportError:self.skipTest("Optional pydantic unavailable")
        class Mock:
            def __init__(self):self.responses=self;self.calls=[]
            def parse(self,**kwargs):
                inp=json.loads(kwargs["input"][1]["content"]);self.calls.append(inp)
                typ=kwargs["text_format"]
                if "tasks" in inp:
                    assert all(set(t)=={"id","question","format"} for t in inp["tasks"])
                    parsed=typ.model_validate({"answers":[{"id":t["id"],"answer":None} for t in inp["tasks"]]})
                elif "options" in inp:parsed=typ.model_validate({"index":0})
                else:parsed=typ.model_validate({"response":"yes"})
                return SimpleNamespace(status="completed",output_parsed=parsed,model="mock",id="offline",usage=None)
        with TemporaryDirectory() as d:
            mock=Mock();api=CachedAPI("mock",Path(d),2,mock)
            labels={t.id:t.label for t in self.spec.topics}
            u=TranscriptRecipient(api,public_checks(self.spec),labels)
            c=self.spec.topics[0]
            m=Move(Agent.XA,Kind.PRESENT,c.id,next(iter(self.spec.claims)),c.target_claims)
            u.observe(m)
            self.assertNotIn("evidence",public_move(m,labels))
            self.assertTrue(all(v is None for v in u.external_answers(self.queries).values()))
            self.assertTrue(all(v is None for v in u.external_answers(self.queries).values()))
            self.assertEqual(api.count,1);self.assertEqual(len(mock.calls),1)
            q=Move(Agent.XA,Kind.CHECK,c.id,c.assessments[0].question);u.observe(q)
            self.assertTrue(u.answer(q)[1]);self.assertEqual(api.count,2)
            with self.assertRaises(APIBudgetExhausted):u.external_answers(self.queries)

    def test_llm_bank_policy_end_to_end_mock(self):
        try:
            from experiments.iris.iris_task_llm import CachedAPI, TranscriptRecipient, LLMFactory
            import pydantic
        except ImportError:self.skipTest("Optional pydantic unavailable")
        class Mock:
            def __init__(self):self.responses=self
            def parse(self,**kwargs):
                inp=json.loads(kwargs["input"][1]["content"]);typ=kwargs["text_format"]
                if "options" in inp:
                    # Prefer closing once all topics have been presented.
                    i=next((i for i,x in enumerate(inp["options"]) if x["act"]=="close"),0)
                    assert all("evidence" not in o for o in inp["options"])
                    value={"index":i}
                elif "tasks" in inp:value={"answers":[{"id":q["id"],"answer":None} for q in inp["tasks"]]}
                else:value={"response":"yes"}
                return SimpleNamespace(status="completed",output_parsed=typ.model_validate(value),model="mock",id="offline",usage=None)
        with TemporaryDirectory() as d:
            api=CachedAPI("mock",Path(d),100,Mock())
            factory=LLMFactory(self.spec,self.tasks,api)
            def run():
                u=TranscriptRecipient(api,factory.checks,{t.id:t.label for t in self.spec.topics})
                return execute(factory,"llm_policy",(1,),parameters(0),recipient=u,measure_at=(0,10,20))
            a=run();requests=api.count;b=run()
            self.assertEqual(a["trace_sha256"],b["trace_sha256"])
            self.assertEqual(api.count,requests)
            self.assertEqual(a["coverage_success"],1);self.assertIsNone(a["eum_goal_success"])
            self.assertIsNone(a["mae"])

if __name__=="__main__":unittest.main()
