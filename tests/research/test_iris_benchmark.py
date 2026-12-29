"""Regression tests for the isolated real-data experiment."""
from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np
from sklearn.datasets import load_iris

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from experiments.iris.iris_benchmark import jobs, mode_plan
from experiments.iris.iris_benchmark_cases import build_case, fit_fold, folds
from experiments.iris.iris_benchmark_engine import (
    CaseEngineFactory, execute, representative, TREATMENTS)
from experiments.iris.iris_benchmark_user import SimulatedUser, UserParameters, parameters
from experiments.iris.iris_benchmark_analysis import intervals, trace_curves
import pandas as pd


class IrisBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fold = folds(1)[0]
        cls.fitted = fit_fold(cls.fold)
        cls.spec, _ = build_case(cls.fitted, cls.fold.test[0])
        cls.factory = CaseEngineFactory(cls.spec)

    def test_full_design(self):
        plan = mode_plan("full", 123, "exact")
        j = jobs(plan)
        self.assertEqual(len(j), 50)
        self.assertEqual(sum(len(ids) for f, ids in j), 1500)
        self.assertEqual(sum(len(ids) for f, ids in j)*plan["streams_per_case"]*len(TREATMENTS), 1050000)
        for repeat in range(10):
            ids = [i for f, ix in j if f.repeat == repeat for i in ix]
            self.assertEqual(sorted(ids), list(range(150)))
        for fold, ix in j:
            self.assertFalse(set(fold.train)&set(ix))
            self.assertEqual(np.bincount(load_iris().target[list(ix)]).tolist(), [10,10,10])

    def test_held_out_evidence(self):
        ds, model, bg, prov, _ = self.fitted
        self.assertTrue(set(bg)<=set(self.fold.train))
        self.assertEqual(len(bg),30)
        for i in (self.fold.test[0],self.fold.test[10],self.fold.test[20]):
            spec,_=build_case(self.fitted,i)
            md=spec.metadata
            self.assertNotIn(i,prov["train_indices"])
            self.assertIn(md["counterfactual"]["foil_train_index"],prov["train_indices"])
            self.assertNotEqual(md["case_predicted_class"],md["counterfactual"]["modified_predicted_class"])
            self.assertEqual(Fraction(md["baseline"])+sum(map(Fraction,md["contributions"].values())),Fraction(md["prediction"]))
            self.assertEqual(int(model.predict([md["instance"]])[0]),md["target_class"])
            self.assertTrue(2<=len(spec.topics)<=6)
            self.assertTrue(all(len(t.assessments)==3 for t in spec.topics))
            self.assertEqual(len(set(t.target_claims for t in spec.topics)),len(spec.topics))

    def test_deterministic_paired_feedback(self):
        c=self.spec.topic_ids[0]; topic=self.spec.topic(c)
        check=Move(Agent.XA,Kind.CHECK,c,topic.assessments[0].question)
        key=(1,0,0,0,0)
        for p,expected in [("0",False),("1",True)]:
            user=SimulatedUser(self.spec,key,UserParameters("exogenous",positive_probability=p))
            self.assertEqual(user.answer(check)[1],expected)
            self.assertIsNone(user.latent_scores())
        user=SimulatedUser(self.spec,key,UserParameters("evidence_conditioned",prior="0",acquisition="1"))
        self.assertFalse(user.answer(check)[1])
        self.assertEqual(user.latent_scores()[c],0)
        user.present(Move(Agent.XA,Kind.PRESENT,c,"test",topic.target_claims),topic.target_claims)
        self.assertTrue(user.answer(check)[1])
        self.assertEqual(user.latent_scores()[c],1)
        self.assertTrue(all(v==0 for k,v in user.latent_scores().items() if k!=c))
        a=SimulatedUser(self.spec,key,parameters(0))
        b=SimulatedUser(self.spec,key,parameters(0))
        self.assertEqual([a.answer(check) for _ in range(20)],[b.answer(check) for _ in range(20)])

    def test_representative_matches_exhaustive(self):
        K=tuple(sorted(self.spec.evidence_registry.evidence,key=str))
        subsets=[frozenset(s) for n in range(1,len(K)+1) for s in combinations(K,n)]
        for t in self.spec.topics:
            required=t.target_claims
            expected=min((s for s in subsets if required<=s),key=lambda s:tuple(sorted(map(str,s))))
            self.assertEqual(representative(frozenset(K),required),expected)

    def test_induced_model_reference(self):
        e,_=self.factory.create("full")
        g=e.global_eum
        active=e.state.M.q.arguments
        self.assertEqual(g.induce(active),g.model.induce(active))
        obs=list(sorted(g.obs.values(), key=str))
        for n in (1,5,20):
            self.assertEqual(g.induce(active|set(obs[:n])),g.model.induce(active|set(obs[:n])))

    def test_stock_engine_and_optimized_agree(self):
        key=(4,0,0,self.fold.test[0],0)
        params=UserParameters("exogenous",positive_probability="1")
        a=execute(self.factory,"full",SimulatedUser(self.spec,key,params),audit=True)
        b=execute(self.factory,"full",SimulatedUser(self.spec,key,params),optimized=False)
        self.assertEqual(a["trace_sha256"],b["trace_sha256"])
        self.assertEqual(a["success"],1)
        self.assertEqual(a["moves"],b["moves"])
        self.assertEqual(a["answers"],b["answers"])

    def test_all_treatments_with_replay(self):
        key=(5,0,0,self.fold.test[0],2)
        for t in TREATMENTS:
            with self.subTest(treatment=t):
                a=execute(self.factory,t,SimulatedUser(self.spec,key,parameters(2)),audit=True)
                b=execute(self.factory,t,SimulatedUser(self.spec,key,parameters(2)))
                self.assertEqual(a["trace_sha256"],b["trace_sha256"])
                self.assertEqual(a["mae_prefix"],b["mae_prefix"])
                self.assertEqual(a["faithful"],1)

    def test_curve_and_cluster_arithmetic(self):
        g=pd.DataFrame({"success":[1,0],"answers":[2,1],"mae_prefix":["[0.2,0.3,0.1]","[0.4,0.5]"]})
        s,err=trace_curves(g,"evidence_conditioned")
        np.testing.assert_array_equal(s[:4],[0,0,1,1])
        np.testing.assert_allclose(err[:4],[.6,.8,.6,.6])
        a,b,c=intervals(np.array([[.25,.5],[.25,.5]]),np.array([[2,0],[1,1],[0,2]]))
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(a,c)
        with self.assertRaises(ValueError):trace_curves(g,"exogenous")


if __name__ == "__main__":
    unittest.main()
