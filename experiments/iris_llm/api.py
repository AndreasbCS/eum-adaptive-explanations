"""Trial-isolated structured response cache and study-wide metering."""
from pathlib import Path
import json
import os
from collections import Counter
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_benchmark import write_json

class BudgetReached(RuntimeError):
    """Stop without discarding previous results or responses."""

class ReplayMissing(RuntimeError):
    """A replay may never issue a live request."""

PILOT_MODEL="gpt-4.1-mini-2025-04-14"
PILOT_RATES=(0.40,0.10,1.60)  # USD per million input, cached input, output


def token_usage(u):
    if not u:return None
    i=int(u["input_tokens"]);o=int(u["output_tokens"])
    c=int((u.get("input_tokens_details") or {}).get("cached_tokens",0))
    if not (0<=c<=i and o>=0):raise ValueError("Invalid token usage")
    return i,c,o


def usd(tokens,rates):
    if tokens is None or rates is None:return None
    i,c,o=tokens; a,b,d=rates
    return ((i-c)*a+c*b+o*d)/1e6


class Ledger:
    """Append durable attempt before a request; count failed attempts too."""
    def __init__(self,path,max_calls,rates=None,soft_usd=None):
        self.path=Path(path);self.max_calls=max_calls;self.rates=rates;self.soft_usd=soft_usd
        self.attempts={};self.responses={}
        if self.path.exists():
            for n,line in enumerate(self.path.read_text(encoding="utf-8").splitlines(),1):
                try:d=json.loads(line);self._register(d)
                except (ValueError,KeyError,TypeError) as e:
                    raise ValueError(f"Corrupt API ledger, line {n}; do not discard it") from e
    def _register(self,d):
        a=d["attempt"]
        if d["event"]=="attempt":
            if a!=len(self.attempts)+1:raise ValueError("Nonconsecutive attempt ID")
            self.attempts[a]=d
        elif d["event"]=="response":
            if a not in self.attempts or a in self.responses:raise ValueError("Invalid response linkage")
            self.responses[a]=d
        else:raise ValueError("Unknown API ledger event")
    def append(self,d):
        self._register(d)
        with self.path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+"\n")
            f.flush();os.fsync(f.fileno())
    @property
    def count(self):return len(self.attempts)
    def summary(self):
        rows=[token_usage(r.get("usage")) for r in self.responses.values()]
        total=tuple(sum(r[k] for r in rows if r is not None) for k in range(3))
        return dict(attempts=self.count,received_responses=len(self.responses),
                    unknown_usage_attempts=self.count-sum(r is not None for r in rows),
                    input_tokens=total[0],cached_input_tokens=total[1],output_tokens=total[2],
                    known_token_cost_usd=usd(total,self.rates),rates_per_million=self.rates,
                    requests_by_kind=dict(Counter(r["kind"] for r in self.attempts.values())))
    def begin(self,trial,key,kind):
        if self.count>=self.max_calls:raise BudgetReached(f"Study-wide request cap reached ({self.max_calls})")
        known=self.summary()["known_token_cost_usd"] if self.soft_usd is not None else None
        if known is not None and known>=self.soft_usd:
            raise BudgetReached(f"Known token cost reached soft USD stop ({self.soft_usd})")
        a=self.count+1;self.append(dict(event="attempt",attempt=a,trial=trial,key=key,kind=kind))
        return a


class TrialAPI:
    """Only reuse responses within the same case/treatment (or its replay)."""
    def __init__(self,model,path,trial,ledger,client=None,replay=False):
        self.model=model;self.path=Path(path);self.trial=trial;self.ledger=ledger
        self.client=client;self.replay=replay;self.used={}
        self.path.mkdir(parents=True,exist_ok=True)
    def request(self,kind,system,payload,schema):
        schema_hash=digest(schema.model_json_schema())
        request=dict(version=1,trial=self.trial,kind=kind,model_requested=self.model,
                     system=system,payload=payload,schema_sha256=schema_hash)
        key=digest(request);p=self.path/(key+".json")
        if p.exists():
            record=json.loads(p.read_text(encoding="utf-8"))
            if record["sha256"]!=digest(record["body"]):raise ValueError("Corrupt response receipt")
            body=record["body"]
            if body["request"]!=request or body["model_resolved"]!=self.model:
                raise ValueError("Cached request or model mismatch")
            a=body["attempt"]
            if self.ledger.attempts.get(a,{}).get("key")!=key or self.ledger.attempts[a]["trial"]!=self.trial:
                raise ValueError("Unlinked cached receipt")
            entry=self.ledger.responses.get(a,{})
            if entry.get("model_resolved")!=self.model or entry.get("usage")!=body["usage"] or entry.get("response_id")!=body["response_id"]:
                raise ValueError("Response ledger disagrees with receipt")
            value=schema.model_validate(body["response"])
        else:
            if self.replay:raise ReplayMissing(f"Missing cached receipt for {self.trial}/{kind}")
            a=self.ledger.begin(self.trial,key,kind)
            # Do not silently retry or switch models. Retain the successful or
            # failed response's token usage when the API supplies it.
            r=self.client.responses.parse(model=self.model,store=False,
                input=[{"role":"system","content":system},
                       {"role":"user","content":json.dumps(payload,ensure_ascii=False)}],
                text_format=schema)
            u=getattr(r,"usage",None);u=u.model_dump() if u is not None else None
            resolved=getattr(r,"model",None);rid=getattr(r,"id",None)
            self.ledger.append(dict(event="response",attempt=a,model_resolved=resolved,response_id=rid,
                                    status=getattr(r,"status",None),usage=u))
            if resolved!=self.model:raise ValueError(f"Model snapshot mismatch: requested {self.model}, got {resolved}")
            if getattr(r,"status",None)!="completed" or getattr(r,"output_parsed",None) is None:
                raise RuntimeError("Incomplete/refused model response; study stopped, prior receipts retained")
            value=schema.model_validate(r.output_parsed.model_dump())
            body=dict(request=request,attempt=a,model_resolved=resolved,response_id=rid,usage=u,response=value.model_dump())
            record=dict(body=body,sha256=digest(body));write_json(p,record)
        self.used[key]=record["sha256"]
        return value
