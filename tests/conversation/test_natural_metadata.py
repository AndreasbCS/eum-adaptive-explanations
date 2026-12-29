"""Hybrid metadata routing, formal acquisition, and versioned interactive replay."""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.language.metadata import POLICY, hybrid_schema, canonical_hybrid_route
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V6_VERIFIER_SHA256
from adaptive_explanations.xai.model_metadata import (OP, TOPIC, PROFILE, make_metadata_scenario,
                                                  make_interactive_scenario)
from adaptive_explanations.replay.metadata import verify_metadata_trace
from adaptive_explanations.scenarios.registry import available_scenarios, load_scenario


class MetadataMock:
    def __init__(self):
        self.responses=self
        self.calls=[]
    def parse(self, **kw):
        p=json.loads(kw["input"][1]["content"]); self.calls.append(p)
        if p["purpose"]=="natural_move":
            raw=p["user_text"].casefold()
            if "model about" in raw:
                selection="background_overview"
            elif "classes" in raw:
                selection="background_classes"
            elif "training" in raw:
                selection="background_training"
            elif "accuracy" in raw:
                selection="background_evaluation" if "background_evaluation" in p["allowed_routes"] else "unavailable"
            elif "formally explain" in raw or "explain the model" in raw:
                selection="move_"+str(next(i for i,o in enumerate(p["options"]) if o["topic"]==TOPIC and o["kind"] in {"open","ask"}))
            elif "correlation" in raw:
                selection="unavailable"
            elif "petal" in raw:
                selection="move_"+str(next(i for i,o in enumerate(p["options"]) if o["topic"]=="attribution" and o["kind"] in {"open","ask"}))
            else:
                selection="unavailable"
            out={"selection":selection,"reason":"scripted mapping","clarification":""}
        elif p["purpose"]=="natural_present":
            # Use only acquired, selected operation facts; no free use of
            # background when generating a formal PRESENT.
            items=[(k,v) for k,v in p["facts"].items() if v["operation"]=="local_attribution"]
            if items:
                text="Local contributions: "+"; ".join(f"{v['key']}: {v['readable_values']['contribution_percentage_points']:+.1f} percentage points" for k,v in items)
                ids=[k for k,v in items]
            else:
                items=list(p["facts"].items())
                text=" ".join(v["fact"]["text"] for k,v in items)
                ids=[k for k,v in items]
            out={"candidates":[{"text":text,"evidence_ids":ids}]}
        elif p["purpose"]=="natural_review":
            out={"supported":True,"relevant":True,"required_evidence_ids":p["proposed_evidence_ids"],"reason":"mock review"}
        elif p["purpose"]=="natural_observation":
            out={"observation":"none"}
        else:
            raise AssertionError(p["purpose"])
        return SimpleNamespace(status="completed",output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned",id=f"mock-{len(self.calls)}")


class MetadataTests(unittest.TestCase):
    def begin(self, *, natural=True, scenario="iris_classification",version=2,profile=True):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        mock=MetadataMock()
        client=self.enterContext(TestClient(create_app(model="mock-pinned",client=mock)))
        r=client.post("/sessions",json={"use_openai":natural,"natural_conversation":natural,
                                      "interactive_metadata":profile,"scenario_id":scenario,"scenario_version":version,
                                      "natural_policy_version":7})
        self.assertEqual(r.status_code,200,r.text)
        s=r.json()
        self.assertIn(TOPIC,s["scenario_view"]["topic_labels"] if profile or natural else {TOPIC:"test"})
        return client, "/sessions/"+s["session_id"],s,mock

    def send(self,c,u,s,text,endpoint="message"):
        r=c.post(u+"/"+endpoint,json={"revision":s["revision"],"text":text})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def choose(self,c,u,s,kind,topic,positive=None):
        opts=[o for o in s["options"] if o["kind"]==kind and o["topic"]==topic]
        if positive is not None:
            opts=[o for o in opts if o["label"].strip().casefold()=="yes"] if positive else [o for o in opts if o["label"].strip().casefold()=="no"]
        self.assertTrue(opts,s["options"])
        r=c.post(u+"/turn",json={"revision":s["revision"],"index":opts[0]["index"]})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def test_registered_originals_preserved_and_profile_mapped(self):
        for r in available_scenarios():
            with self.subTest(scenario=r.id,version=r.version):
                old=load_scenario(r.id,version=r.version)
                natural=make_metadata_scenario(r.id,r.version)
                _,controlled,_=make_interactive_scenario(scenario_id=r.id,scenario_version=r.version)
                self.assertNotIn(TOPIC,old.topic_ids)
                self.assertNotIn(OP,old.results)
                for data in (natural,controlled):
                    self.assertEqual(data.topic_ids,(*old.topic_ids,TOPIC))
                    self.assertEqual(data.topic(TOPIC).operations,(OP,))
                    self.assertEqual(data.topic(TOPIC).target_claims,data.results[OP])
                    self.assertEqual(data.metadata["interaction_profile"],PROFILE)
                    self.assertTrue(all(OP in data.topic(c).operations for c in old.topic_ids))
                    self.assertEqual(data.metadata["background_metadata"]["purpose"], natural.metadata["background_metadata"]["purpose"])
                self.assertEqual(natural.evidence.manifest()["executions"],[])
                self.assertEqual(natural.evidence.facts([]),{})
                execution=natural.evidence.materialize(OP)
                self.assertEqual(execution.evidence,natural.results[OP])
                self.assertEqual(natural.evidence.materialize(OP),execution)
                self.assertEqual([x["cache_hit"] for x in natural.evidence.events],[False,True])
                self.assertEqual(natural.evidence.facts([]),{})
                self.assertEqual(len(natural.evidence.facts(natural.results[OP])),len(natural.results[OP]))
                for op in old.results:
                    self.assertEqual(old.results[op],controlled.results[op])
        self.assertEqual(source_fingerprint("natural_conversation_v6")["conversational_replay.py"],V6_VERIFIER_SHA256)

    def test_background_exchange_no_formal_change_and_metadata_topic(self):
        c,u,s,mock=self.begin()
        self.assertEqual(s["interface_policy"],POLICY)
        first=c.get(u+"/trace").json()
        with patch("adaptive_explanations.xai.model_metadata.retrieve_metadata", side_effect=AssertionError("background must not compute")):
            r=self.send(c,u,s,"what is this model about?")
            self.assertFalse(r["accepted"])
            self.assertTrue(r["routing_exchange"])
            self.assertIn("Iris flower",r["reply"])
            s=r["state"]
            r=self.send(c,u,s,"What are the classes?","interpret")
            self.assertEqual(r["index"],-1)
            self.assertIn("versicolor",r["reply"])
            s=r["state"]
        self.assertEqual(s["revision"],0)
        self.assertEqual(len(s["messages"]),4)
        self.assertEqual(s["messages"][-1]["source"],"model_metadata")
        trace=c.get(u+"/trace").json()
        self.assertEqual(trace["turns"],[])
        self.assertEqual(trace["initial"],first["initial"])
        self.assertEqual(trace["replay_manifest"]["operation_evidence"]["executions"],[])
        self.assertTrue(verify_natural(trace)["verified"],verify_natural(trace))
        # Explicit formal request uses the new topic, same operation machinery.
        r=self.send(c,u,s,"Explain the model overview.")
        self.assertTrue(r["accepted"],r)
        s=r["state"]
        trace=c.get(u+"/trace").json()
        self.assertEqual([t["move"]["kind"] for t in trace["turns"]],["open","compute","present","check"])
        self.assertEqual(trace["turns"][0]["move"]["topic"],TOPIC)
        self.assertEqual(trace["turns"][0]["evidence"],[])
        self.assertEqual(trace["turns"][1]["move"]["operation"],OP)
        self.assertEqual(trace["turns"][1]["evidence"],trace["result_function"][OP])
        self.assertEqual(trace["turns"][2]["claims"],trace["result_function"][OP])
        self.assertEqual(s["revision"],4)
        # Background during a check is not an answer or observation.
        before=trace["turns"][-1]
        r=self.send(c,u,s,"What was the training dataset?")
        self.assertFalse(r["accepted"])
        s=r["state"]
        trace=c.get(u+"/trace").json()
        self.assertEqual(trace["turns"][-1],before)
        self.assertEqual(s["revision"],4)
        s=self.choose(c,u,s,"answer",TOPIC,True)
        s=self.choose(c,u,s,"open","attribution")
        trace=c.get(u+"/trace").json()
        self.assertEqual(sum(t["move"]["operation"]==OP for t in trace["turns"]),1)
        self.assertTrue(any(t["move"]["operation"]=="local_attribution" for t in trace["turns"]))
        self.assertTrue(verify_natural(trace)["verified"],verify_natural(trace))
        self.assertEqual(trace["replay_manifest"]["version"],11)
        # Background remains visible in interpreter context, not in K before COMPUTE.
        routes=[a for a in trace["grounding_records"] if a.get("raw_route_output")]
        self.assertEqual(routes[2]["input"]["chat_history"][0]["text"],"what is this model about?")
        for change in ("reply","selection","metadata"):
            altered=copy.deepcopy(trace)
            if change=="reply":
                altered["replay_manifest"]["routing_exchanges"][0]["reply"]="Fabricated metadata"
            elif change=="selection":
                next(a for a in altered["grounding_records"] if a.get("raw_route_output"))["raw_route_output"]["selection"]="background_classes"
            else:
                next(a for a in altered["grounding_records"] if a.get("raw_route_output"))["input"]["background_metadata"]["overview"]="Fake model"
            self.assertFalse(verify_natural(altered)["verified"],change)

    def test_controlled_interactive_profile_and_replay(self):
        c,u,s,_=self.begin(natural=False)
        self.assertTrue(c.get("/config").json()["interactive_metadata_available"])
        self.assertEqual(s["interface_policy"],"conversational_v4")
        self.assertEqual(s["revision"],0)
        s=self.choose(c,u,s,"open",TOPIC)
        trace=c.get(u+"/trace").json()
        self.assertEqual(trace["replay_manifest"]["version"],5)
        self.assertEqual(trace["replay_manifest"]["interaction_profile"],PROFILE)
        self.assertEqual(trace["turns"][0]["evidence"],[])
        self.assertEqual(trace["turns"][1]["move"]["operation"],OP)
        self.assertEqual(trace["turns"][2]["claims"],trace["result_function"][OP])
        s=self.choose(c,u,s,"answer",TOPIC,True)
        s=self.choose(c,u,s,"open","attribution")
        s=self.choose(c,u,s,"answer","attribution",True)
        s=self.choose(c,u,s,"open","counterfactual")
        s=self.choose(c,u,s,"answer","counterfactual",True)
        trace=c.get(u+"/trace").json()
        self.assertEqual(s["status"],"success",trace["outcome"])
        result=verify_metadata_trace(trace)
        self.assertTrue(c.post("/replay/verify",json={"trace":trace}).json()["verified"])
        self.assertTrue(result["verified"],result)
        self.assertEqual(sum(t["move"]["operation"]==OP for t in trace["turns"]),1)
        altered=copy.deepcopy(trace)
        altered["replay_manifest"]["interaction_source_sha256"]="0"*64
        self.assertFalse(verify_metadata_trace(altered)["verified"])
        # Legacy API construction remains an explicit, original experimental profile.
        r=c.post("/sessions",json={"scenario_id":"iris_classification","scenario_version":2})
        self.assertEqual(r.status_code,200,r.text)
        self.assertNotIn(TOPIC,r.json()["scenario_view"]["topic_labels"])

    def test_synthetic_unrecorded_accuracy_not_in_background_choices(self):
        c,u,s,mock=self.begin(scenario="synthetic_machine",version=1)
        result=self.send(c,u,s,"What is the accuracy?")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["state"]["revision"],0)
        self.assertNotIn("background_evaluation",mock.calls[-1]["allowed_routes"])
        self.assertIn("do not cover",result["reply"])
        self.assertTrue(verify_natural(c.get(u+"/trace").json())["verified"])


if __name__=="__main__":
    unittest.main()
