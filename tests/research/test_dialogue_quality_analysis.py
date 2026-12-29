import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from experiments.dialogue_quality_analysis.events import prefix_events, requirements
from experiments.dialogue_quality_analysis.analysis import Aggregator


class DialogueQualityAnalysisTests(unittest.TestCase):
    def fixture(self):
        # OPEN, PRESENT, CHECK, negative ANSWER, PRESENT, CHECK, positive ANSWER.
        return pd.DataFrame(dict(t=range(8),requested_topics=[1]*8,revisit=[0]*8,
            request_fulfilment=[0,0,1,1,1,1,1,1],present_effort=[0,0,1,1,1,2,2,2],
            check_effort=[0,0,0,1,1,1,2,2],feedback_positive=[0,0,0,0,0,0,0,1],feedback_negative=[0,0,0,0,1,1,1,1],
            repeat_presentations=[0,0,0,0,0,1,1,1],unneeded_presentations=[0]*8,prior_overlap=[0,0,1,1,1,2,2,2],prior_conflicts=[0]*8,
            context_utility=[.3,.3,.5,.5,.5,.9,.9,.9]))
    def base(self):return dict(condition='informative',policy='adaptive',case_id='c',profile_id='p')
    def test_prefix_events_and_topic_only_reversal(self):
        r,s,p,c=prefix_events(self.fixture(),self.base())
        self.assertEqual(r[0]['latency'],1)
        self.assertEqual(len(s),2);self.assertEqual(len(p),2);self.assertEqual(c,[])
        self.assertTrue(s[0]['immediate_presentation']);self.assertEqual(s[0]['presentation_latency'],1)
        self.assertFalse(s[1]['immediate_presentation']);self.assertTrue(s[1]['topic_reversal'])
        self.assertNotIn('item_reversal',s[1]);self.assertNotIn('topic',s[1])
    def test_prefix_excludes_multitopic_and_withheld_feedback(self):
        x=self.fixture();x['requested_topics']=2
        self.assertEqual(prefix_events(x,self.base())[1],[])
        self.assertEqual(prefix_events(self.fixture(),dict(self.base(),condition='withheld'))[1],[])
    def test_incomplete_prefix_and_request_not_fabricated(self):
        x=self.fixture();x['revisit']=1
        self.assertEqual(prefix_events(x,self.base())[0],[])
        with self.assertRaises(ValueError):prefix_events(x.drop(2),self.base())
    def test_event_weighting_and_undefined(self):
        a=Aggregator(['c1','c2'],100,7);d=pd.DataFrame({'case_id':['c1','c1','c2']})
        a.measure(d,'informative','adaptive','m',[1,1,0]);self.assertAlmostEqual(a.rows[-1]['mean'],2/3)
        a.measure(d,'informative','adaptive','undefined',[0,0,0],[0,0,0]);self.assertTrue(np.isnan(a.rows[-1]['mean']))
        self.assertEqual(a.rows[-1]['case_clusters'],0)
    def test_check_prompt_mapping_against_original(self):
        from experiments.iris.iris_task_recipient import public_checks
        questions={'reference':['Is the model probability for versicolor clear?', 'Is the meaning of the training-reference probability clear?', 'Is the additive reconstruction of the case probability clear?'],
           'feature_2':['Is the direction (sign) of the petal length contribution clear?', 'Is the magnitude of the petal length contribution clear?', 'Is the noncausal interpretation of the petal length attribution clear?'],
           'counterfactual':['Is it clear which measurements are changed and which remain fixed?', 'Is the change in the model probability of versicolor clear?', 'Is the distinction between a model-input counterfactual and a causal intervention clear?']}
        spec=SimpleNamespace(topics=[SimpleNamespace(id=k,assessments=[SimpleNamespace(question=q,positive='Yes',negative='No') for q in v]) for k,v in questions.items()])
        for (topic,q),(_,_,req) in public_checks(spec).items():self.assertEqual(requirements(topic,q,'versicolor'),req)
        with self.assertRaises(ValueError):requirements('reference','unknown','versicolor')

if __name__=='__main__':unittest.main()
