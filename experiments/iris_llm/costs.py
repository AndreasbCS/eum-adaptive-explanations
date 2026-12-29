"""Offline estimate of single-LLM study costs from the actual pilot and computational archives."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import json
import numpy as np
import pandas as pd

from experiments.iris.iris_benchmark import file_sha
from .api import PILOT_MODEL,PILOT_RATES,token_usage,usd
from .runner import make_plan,TREATMENTS,CHECKPOINTS


def measure_count(moves):
    return len({k for k in CHECKPOINTS if k<=moves}|{int(moves)})


def estimate(pilot_zip,cases_zip):
    """Two scenarios: positive feedback and empirical computational paths.
    Uses per-kind mean pilot token lengths, no discount assumption for projections.
    No API calls; longer histories may have higher costs.
    """
    pilot_zip,cases_zip=Path(pilot_zip),Path(cases_zip)
    with ZipFile(pilot_zip) as z:
        records=[json.loads(z.read(n)) for n in z.namelist() if n.startswith("api_cache/") and n.endswith(".json")]
    if not records or {r["model_resolved"] for r in records}!={PILOT_MODEL}:raise ValueError("Expected the pinned pilot model")
    kinds=("confirmation","external_tasks_keyed_v2")
    usage={}
    for k in kinds:
        xs=[token_usage(r["usage"]) for r in records if r["kind"]==k]
        if not xs or any(x is None for x in xs):raise ValueError("Incomplete pilot token usage")
        usage[k]=dict(requests=len(xs),totals=np.sum(xs,axis=0).tolist(),means=np.mean(xs,axis=0).tolist())
    if sum(u["requests"] for u in usage.values())!=len(records):raise ValueError("Unexpected pilot request kinds")
    plan=make_plan();frames=[]
    with ZipFile(cases_zip) as z:
        for c in plan["cases"]:
            base=f"cases/{c['id']}/"
            marker=json.loads(z.read(base+"complete.json"))
            for name,h in marker["sha256"].items():
                if sha256(z.read(base+name)).hexdigest()!=h:raise ValueError("Computational archive hash mismatch")
            metadata=json.loads(z.read(base+"case.json"))["metadata"]
            if metadata["provenance"]["train_indices"]!=c["train"] or metadata["provenance"]["test_indices"]!=c["test"]:
                raise ValueError("Computational case does not match planned fold")
            d=pd.read_csv(BytesIO(z.read(base+"trials.csv.gz")),compression="gzip",usecols=["case_index","topics","treatment","stream","checks","moves"])
            d=d[d.treatment.isin(TREATMENTS)].copy()
            if len(d)!=160 or set(zip(d.treatment,d.stream))!={(t,s) for t in TREATMENTS for s in range(40)}:
                raise ValueError("Unmatched original computational streams")
            if set(d.case_index)!={c["case_index"]}:raise ValueError("Case index mismatch")
            frames.append(d)
    d=pd.concat(frames,ignore_index=True);d["eval_calls"]=d.moves.map(measure_count)
    static=d[d.treatment=="static"].drop_duplicates("case_index")
    rows=[]
    for t,checks_per_topic in (("full",1),("static",0),("reactive",3),("numeric",1)):
        checks=static.topics*checks_per_topic;moves=static.moves+2*checks
        positive=[float(checks.sum()),float(moves.map(measure_count).sum())]
        empirical=d[d.treatment==t].groupby("case_index")[["checks","eval_calls"]].mean().sum().tolist()
        for scenario,counts in (("all_positive",positive),("computational_path_mix",empirical)):
            i,_,o=sum((n*np.array(usage[k]["means"]) for k,n in zip(kinds,counts)),np.zeros(3))
            cost=usd((i,0,o),PILOT_RATES)
            rows.append(dict(scenario=scenario,treatment=t,confirmation_calls=counts[0],evaluation_calls=counts[1],
                             estimated_calls=sum(counts),input_tokens=float(i),output_tokens=float(o),
                             estimated_usd=cost,usd_if_double_input=usd((2*i,0,o),PILOT_RATES)))
    total=np.sum([v["totals"] for v in usage.values()],axis=0).tolist()
    return dict(model=PILOT_MODEL,rates_per_million=PILOT_RATES,pilot_requests=len(records),pilot_usage=usage,
                pilot_cost_usd=usd(tuple(total),PILOT_RATES),pilot_sha256=file_sha(pilot_zip),cases_sha256=file_sha(cases_zip),
                dialogues=600,rows=rows,totals=pd.DataFrame(rows).drop(columns="treatment").groupby("scenario").sum().reset_index().to_dict("records"),
                scope="Projection, not actual charges. All-positive paths are derived from the declared one/three checks per topic; "
                      "mixed paths are from the existing 40 computational streams per case, not a prediction of LLM behavior. "
                      "Assumes no cross-trial caching or cached-input discount, mean per-kind pilot token use, sparse move checkpoints plus terminal; "
                      "longer transcripts, failed attempts, taxes and other pricing can change cost. Double-input scenario tests longer histories.")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True);p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=estimate(a.pilot,a.cases)
    if a.output:
        a.output.parent.mkdir(exist_ok=True,parents=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))
