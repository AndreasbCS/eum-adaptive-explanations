"""Generate an audited API trace with all eight EUM dependencies active."""
import json
from pathlib import Path
import sys
from fastapi.testclient import TestClient

from adaptive_explanations.web import create_app
from tests.conversation.test_natural_intent import IntentMock


def main():
    with TestClient(create_app(model="mock-pinned", client=IntentMock())) as c:
        r = c.post("/sessions", json={"use_openai":True, "natural_conversation":True,
                                     "scenario_id":"synthetic_machine","scenario_version":1})
        r.raise_for_status()
        state = r.json()
        url = "/sessions/" + state["session_id"]
        for text in ("what is the model about", "yes", "Could you explain it again?",
                     "No.", "Please explain the model once more.", "Yes, I understand.",
                     "The model predicts whether a machine should receive an inspection flag."):
            r = c.post(url+"/message", json={"revision":state["revision"],"text":text})
            r.raise_for_status()
            assert r.json()["accepted"], r.text
            state = r.json()["state"]
        trace = c.get(url+"/trace").json()
        assert c.post("/replay/verify",json={"trace":trace}).json()["verified"]
    Path(sys.argv[1]).write_text(json.dumps(trace, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
