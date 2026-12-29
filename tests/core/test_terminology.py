"""Regression tests for the observation vocabulary transition (no API calls)."""
import json
from copy import deepcopy
import unittest
from adaptive_explanations.core.eum import ObservationType, profile_dependencies, NORMATIVE_PROFILE, ATTACK_DEPENDENCIES
from adaptive_explanations.scenarios.factory import scripted
from adaptive_explanations.replay.trace import export
from adaptive_explanations.replay.terminology import migrate_trace
from adaptive_explanations.replay import verify_trace


class TerminologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e,d=scripted(profile='first_negative')
        cls.current=json.loads(json.dumps(export(e,d)))
        cls.old=migrate_trace(cls.current,reverse=True)

    def test_exact_vocabulary(self):
        self.assertEqual({o.value for o in ObservationType},{'request','positive','negative','demonstrate'})
        self.assertEqual(NORMATIVE_PROFILE,'pen_nep')
        self.assertEqual(set(profile_dependencies()),{'KU','UN','RN','PU','NU','DK','PEN','NEP'})
        self.assertEqual(ATTACK_DEPENDENCIES,{'UN','NU','PEN','NEP'})

    def test_roundtrip_and_controlled_archive(self):
        self.assertEqual(migrate_trace(self.old),self.current)
        self.assertEqual(self.old['trace_schema_version'],2)
        self.assertEqual(self.current['trace_schema_version'],3)
        original=deepcopy(self.old)
        report=verify_trace(self.old)
        self.assertTrue(report['verified'],report)
        self.assertTrue(report['terminology_migration'])
        self.assertEqual(self.old,original)

    def test_reject_mixed_schema_and_tampering(self):
        bad=deepcopy(self.old)
        bad['observation_model']='pen_nep'
        self.assertFalse(verify_trace(bad)['verified'])
        bad=deepcopy(self.old)
        bad['initial']['strengths']['K:attribution']='0'
        self.assertFalse(verify_trace(bad)['verified'])

    def test_raw_text_and_model_provenance_preserved(self):
        r=deepcopy(self.current)
        r['grounding_records']=[{'input':{'history':[],'options':[],'user_text':'Are correct and incorrect labels right?'},'output':{'index':-1,'reason':'correct'}},
             {'input':{'history':[],'rubric_allowed_observations':[{'kind':'positive','topic':'correct'}]},'output':{'observations':[{'kind':'positive','topic':'correct'}]}}]
        r['model_metadata']['custom_note']='correct incorrect CEI IEC'
        old=migrate_trace(r,reverse=True)
        self.assertEqual(old['grounding_records'][0],r['grounding_records'][0])
        self.assertEqual(old['grounding_records'][1]['output']['observations'],[{'kind':'correct','topic':'correct'}])
        self.assertEqual(old['model_metadata'],r['model_metadata'])
        self.assertEqual(migrate_trace(old),r)
