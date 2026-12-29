"""Optional UI fixture generator: genuine local HTTP API responses, mock NLP."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from fastapi.testclient import TestClient
from experiments.legacy.iris_experiment import run_profile
from adaptive_explanations.web import create_app


def parse(**kwargs):
    payload = json.loads(kwargs["input"][-1]["content"])
    if "options" in payload:
        raw = payload["user_text"]
        if raw == "Why did it predict versicolor?":
            index = next(i for i, o in enumerate(payload["options"])
                         if o["kind"] == "open" and o["topic"] == "attribution")
        elif raw == "Yes, that makes sense.":
            index = next(i for i, o in enumerate(payload["options"])
                         if o["kind"] == "answer" and o["utterance"] == "Yes")
        else:
            index = -1
        output = {"index": index, "reason": "Mock grounding for DOM-contract test"}
    else:
        output = {"observations": payload["rubric_allowed_observations"]}
    return SimpleNamespace(status="completed", output_parsed=kwargs["text_format"].model_validate(output),
                           id="mock-fixture", model="mock-fixture")


def main():
    iris_archive, _ = run_profile("positive", scenario_version=1)
    mock = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    steps, traces = [], {}
    with TestClient(create_app(model="mock", client=mock)) as client:
        def call(method, path, body=None):
            r = client.request(method, path, **({"json": body} if body is not None else {}))
            r.raise_for_status()
            result = r.json()
            steps.append({"method": method, "path": path, "body": body, "result": result})
            return result
        def start(identity, openai=False):
            return call("POST", "/sessions", {"condition":"full", "observation_model":"pen_nep",
                        "use_openai":openai, "llm_observations":openai, "natural_conversation":False, "natural_policy_version":14, "controlled_policy_version":6, "scenario_id":identity, "scenario_version":2 if identity=="iris_classification" else 1})
        def opt(url, state, kind, topic=None):
            option = next(o for o in state["options"] if o["kind"] == kind and
                          (topic is None or o["topic"] == topic))
            return call("POST", url+"/turn", {"revision":state["revision"],"index":option["index"],"confirm":False})
        def capture(url, name):
            traces[name]=call("GET",url+"/trace")
        config = call("GET","/config")
        # Preserve this fixture's non-metadata scenarios; metadata profile
        # and the new setup matrix are exercised by separate regression tests.
        config["interactive_metadata_available"] = False
        assert config["default_scenario"]["id"] == "synthetic_machine"
        s=start("synthetic_machine"); a="/sessions/"+s["session_id"]; capture(a,"synthetic_initial")
        s=opt(a,s,"open","attribution"); capture(a,"synthetic_open")
        # Open an independently recorded Iris trace while the synthetic chat is live.
        report=call("POST","/replay/verify",{"trace":iris_archive}); assert report["verified"]
        capture(a,"synthetic_return")
        call("POST",a+"/abort",{})
        s=start("iris_classification",True); b="/sessions/"+s["session_id"]; capture(b,"iris_initial")
        p=call("POST",b+"/interpret",{"revision":s["revision"],"text":"Why did it predict versicolor?"})
        capture(b,"iris_proposal")
        s=call("POST",b+"/turn",{"revision":s["revision"],"index":p["index"],"confirm":True})
        capture(b,"iris_open")
        p=call("POST",b+"/interpret",{"revision":s["revision"],"text":"Yes, that makes sense."})
        assert p["index"] >= 0; capture(b,"iris_answer_preview")
        response=call("POST",b+"/message",{"revision":s["revision"],"text":"Yes, that makes sense."})
        assert response["accepted"]; s=response["state"]; capture(b,"iris_answer")
        s=opt(b,s,"open","counterfactual"); capture(b,"iris_counterfactual")
        s=opt(b,s,"answer","counterfactual"); capture(b,"iris_final")
        assert s["status"]=="success"
        report=call("POST","/replay/verify",{"trace":traces["iris_final"]}); assert report["verified"]
        old=traces["synthetic_open"].copy(); del old["scenario_view"]
        report=call("POST","/replay/verify",{"trace":old}); assert report["verified"]
        capture(b,"iris_return")
    Path(sys.argv[1]).write_text(json.dumps({"steps":steps,"traces":traces,"iris_archive":iris_archive,
                                           "legacy_synthetic":old}, ensure_ascii=False),encoding="utf-8")
    print("PASS: real API fixture, selected sessions, mock NLP and all verification reports")


if __name__=="__main__":
    main()
