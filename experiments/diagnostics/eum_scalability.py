"""Benchmark the existing EUM implementation without changing its semantics.

Dense deterministic size sweeps and observation prefixes. Timings are technical
replications on one machine; not independent samples or formal complexity proofs.
"""
from __future__ import annotations

from adaptive_explanations.compatibility.sources import source_path
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from math import isclose
import os
from pathlib import Path
import platform
import statistics
import time

from adaptive_explanations.core.eum import Observation, ObservationType, dfquad, full_minimal_eum, qbaf_py_dfquad, OBSERVATION_MODELS
from experiments.diagnostics.eum_structure import (ROOT, check_size, count_edges, active_counts, independent_strengths,
                            require, topic_names, write_csv, write_json)

DEFAULT_PLAN = ROOT / "configs/eum_studies/scalability.json"
PRIORS = {"K":"2/5", "U":"1/5", "N":"1/2"}
WEIGHTS = {"request":"4/5", "positive":"3/5", "negative":"3/5", "demonstrate":"3/5"}
SCOPE = ("Dense technical runtime measurements of the existing generated inclusion-minimal EUM implementation. "
         "Wall-clock medians and interquartile ranges on this machine, not theoretical complexity proofs. "
         "The fixed-size families are synthetic activated subsets; prefix families are EUM activation streams, not legal dialogues. "
         "No language, XAI, policy, human understanding, or memory benchmark. Reference Fraction arithmetic is exact; "
         "block streams avoid explosive alternating rational histories. External QBAF-Py timing is the entire adapter, not its isolated C kernel.")
PHASES = ("construct", "initial", "apply", "reference", "qbaf_py", "update_and_reference")


def normalize_plan(raw):
    keys={"schema_version","topic_max","horizon_max","fixed_horizon","fixed_topics","activation_steps","repetitions","profiles"}
    require(isinstance(raw,dict) and set(raw)==keys and raw["schema_version"]==1,"Invalid benchmark plan fields/schema")
    p=dict(raw)
    for key in keys-{"schema_version","profiles"}:
        require(type(p[key]) is int and p[key]>0,f"Invalid {key}")
    require(4<=p["fixed_horizon"]<=p["horizon_max"] and p["horizon_max"]>=4,"Need at least four time slots")
    require(2<=p["activation_steps"]<=240 and 2<=p["repetitions"]<=15,"Use 2..240 activation events and 2..15 technical repetitions")
    require(p["topic_max"]<=200 and p["horizon_max"]<=240,"Dense study guards: <=200 topics and <=240 time points")
    require(isinstance(p["profiles"],list) and p["profiles"] and set(p["profiles"])<=set(OBSERVATION_MODELS),"Invalid profiles")
    p["profiles"]=[x for x in OBSERVATION_MODELS if x in p["profiles"]]
    for profile in p["profiles"]:
        for c,h in ((p["topic_max"],p["fixed_horizon"]),(p["fixed_topics"],p["horizon_max"]),(1,p["activation_steps"])):
            check_size(c,h,profile)
    return p


def timed(fn):
    start=time.perf_counter_ns(); result=fn(); return result,(time.perf_counter_ns()-start)/1_000_000


def global_model(names,h,profile):
    return full_minimal_eum(names,range(1,h+1),priors=PRIORS,
                            weights={ObservationType(k):v for k,v in WEIGHTS.items()},observation_model=profile)


def initial(G):
    return G.initial(set(G.know.values())|set(G.und.values())|set(G.need.values()))


def fixed_history(names, per_topic):
    # Four distinct evidence kinds at four times. Different topics may have an
    # observation at the same time: this is a synthetic induced subset, not a dialogue.
    kinds=(ObservationType.NEGATIVE,ObservationType.POSITIVE,ObservationType.REQUEST,ObservationType.DEMONSTRATE)
    return tuple(Observation(k,c,t) for c in (names if per_topic else names[:1]) for t,k in enumerate(kinds,1))


def prefix_history(n,series):
    require(series in ("positive_only","negative_then_positive"),"Unknown prefix stream")
    return tuple(Observation(ObservationType.NEGATIVE if series=="negative_then_positive" and i<=n//2 else ObservationType.POSITIVE,"c001",i) for i in range(1,n+1))


def exact_digest(values):
    """Avoid decimal conversion limits for long exact Fraction computations."""
    h=sha256()
    for key,v in sorted(values.items()):
        h.update(key.encode()+b"\0")
        for num in (v.numerator,v.denominator):
            b=num.to_bytes(max(1,(num.bit_length()+7)//8),"big",signed=False)
            h.update(len(b).to_bytes(8,"big"));h.update(b)
    return h.hexdigest()


def measured_strengths(M,external):
    values,ref=timed(lambda:dfquad(M.q))
    other=None
    if external:
        ext,other=timed(lambda:qbaf_py_dfquad(M.q))
        require(set(ext)==set(values) and all(isclose(float(v),ext[a],rel_tol=0,abs_tol=1e-10) for a,v in values.items()),"External backend mismatch")
    return values,ref,other


def graph_metadata(G,M,names,h,events,values):
    profile=G.dependency_profile
    gcounts=count_edges(len(names),h,profile); acounts=active_counts(len(names),events,profile)
    require(len(G.q.arguments)==len(names)*(3+4*h) and len(G.q.attacks)+len(G.q.supports)==sum(gcounts.values()),"Global size disagreement")
    require(len(M.q.arguments)==3*len(names)+len(events) and len(M.q.attacks)+len(M.q.supports)==sum(acounts.values()),"Active size disagreement")
    require(values==independent_strengths(names,events,PRIORS,WEIGHTS,profile),"Independent exact oracle mismatch")
    u=[values[M.und[c]] for c in names]
    return {"topics":len(names),"horizon":h,"observations":len(events), "global_arguments":len(G.q.arguments),
            "global_edges":len(G.q.attacks)+len(G.q.supports),"active_arguments":len(M.q.arguments),
            "active_edges":len(M.q.attacks)+len(M.q.supports),"temporal_edges":acounts["PEN"]+acounts["NEP"],
            "max_denominator_bits":max(v.denominator.bit_length() for v in values.values()),
            "u_first":float(u[0]),"u_min":float(min(u)),"strength_sha256":exact_digest(values)}


def row(family,series,profile,x,rep,meta,construct,init,apply,reference,external):
    return {"family":family,"series":series,"profile":profile,"x":x,"rep":rep,**meta,
            "construct_ms":construct,"initial_ms":init,"apply_ms":apply,"reference_ms":reference,
            "qbaf_py_ms":external,"update_and_reference_ms":apply+reference if apply is not None else None}


def fixed_case(family,x,rep,profile,p,external):
    c,h=(x,p["fixed_horizon"]) if family=="topics" else (p["fixed_topics"],x)
    names=topic_names(c); events=fixed_history(names,family=="topics")
    G,build=timed(lambda:global_model(names,h,profile))
    M0,init=timed(lambda:initial(G))
    # Preparation deliberately not included in the measured single-observation update.
    previous=G.apply(M0,events[:-1]); M,apply=timed(lambda:G.apply(previous,events[-1:]))
    values,ref,ext=measured_strengths(M,external)
    meta=graph_metadata(G,M,names,h,events,values)
    return row(family,"fixed_history",profile,x,rep,meta,build,init,apply,ref,ext)


def prefix_run(series,rep,profile,p,external):
    n=p["activation_steps"]; names=topic_names(1); events=prefix_history(n,series)
    G,build=timed(lambda:global_model(names,n,profile)); M,init=timed(lambda:initial(G))
    result=[]
    for i in range(n+1):
        apply=None
        if i:
            previous=M; M,apply=timed(lambda:G.apply(previous,(events[i-1],)))
        values,ref,ext=measured_strengths(M,external)
        meta=graph_metadata(G,M,names,n,events[:i],values)
        result.append(row("prefix",series,profile,i,rep,meta,build if i==0 else None,init if i==0 else None,apply,ref,ext))
    return result


def summarize(rows,repetitions):
    groups={}
    for r in rows:
        key=tuple(r[k] for k in ("family","series","profile","x"))
        groups.setdefault(key,[]).append(r)
    points=[]; times=[]
    for key,rs in sorted(groups.items()):
        require(sorted(r["rep"] for r in rs)==list(range(1,repetitions+1)),f"Missing/duplicate technical repetitions: {key}")
        base={k:v for k,v in rs[0].items() if k!="rep" and not k.endswith("_ms")}
        require(all(all(r[k]==v for k,v in base.items()) for r in rs),f"Non-deterministic shape or exact strengths: {key}")
        points.append(base)
        for phase in PHASES:
            vals=[r[phase+"_ms"] for r in rs if r[phase+"_ms"] is not None]
            if not vals: continue
            require(len(vals)==repetitions and all(v>=0 for v in vals),"Invalid timing samples")
            q1,_,q3=statistics.quantiles(vals,n=4,method="inclusive")
            times.append({**dict(zip(("family","series","profile","x"),key)),"phase":phase,"n":len(vals),"median_ms":statistics.median(vals),"q25_ms":q1,"q75_ms":q3,"min_ms":min(vals),"max_ms":max(vals)})
    return points,times


def run(raw,external=False,progress=False):
    p=normalize_plan(raw)
    if external:
        require(importlib.util.find_spec("qbaf") is not None,"QBAF-Py requested but unavailable")
    rows=[]
    # Warm up Python code and the selected backend before recording measurements.
    small=global_model(("c001",),4,p["profiles"][0]); measured_strengths(initial(small),external)
    for rep in range(1,p["repetitions"]+1):
        # Alternate sweep direction/profile order to mitigate systematic warmup/drift.
        profiles=p["profiles"] if rep%2 else list(reversed(p["profiles"]))
        for family,start,end in (("topics",1,p["topic_max"]),("horizon",4,p["horizon_max"])):
            xs=range(start,end+1) if rep%2 else range(end,start-1,-1)
            for i,x in enumerate(xs,1):
                for profile in profiles: rows.append(fixed_case(family,x,rep,profile,p,external))
                if progress and (i%25==0 or i==len(xs)): print(f"Rep {rep}/{p['repetitions']} {family}: {i}/{len(xs)} sizes",flush=True)
        for series in ("positive_only","negative_then_positive"):
            for profile in profiles:
                rows.extend(prefix_run(series,rep,profile,p,external))
                if progress: print(f"Rep {rep}/{p['repetitions']} {series} / {profile}: {p['activation_steps']+1} prefixes",flush=True)
    points,times=summarize(rows,p["repetitions"])
    return rows,points,times


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=DEFAULT_PLAN)
    parser.add_argument("--output",type=Path,default=ROOT/"results/eum_scalability")
    parser.add_argument("--repetitions",type=int)
    parser.add_argument("--qbaf-py",action="store_true",help="Check and time QBAF-Py adapter at every measured state")
    parser.add_argument("--no-plots",action="store_true")
    args=parser.parse_args(argv)
    raw=json.loads(args.plan.read_text(encoding="utf-8"))
    if args.repetitions is not None: raw["repetitions"]=args.repetitions
    p=normalize_plan(raw)
    start=time.perf_counter()
    rows,points,times=run(p,args.qbaf_py,progress=True)
    elapsed=time.perf_counter()-start
    out=args.output/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"); out.mkdir(parents=True,exist_ok=False)
    for filename,data in (("timing_samples.csv",rows),("points.csv",points),("timing_summary.csv",times)):
        write_csv(out/filename,data)
    from collections import Counter
    summary={"technical_state_measurements":len(rows),"distinct_configured_points":len(points),"points_by_family":dict(Counter(r["family"] for r in points)),
             "exact_oracle_checks":len(rows),"repetitions":p["repetitions"],"external_adapter_checks":len(rows) if args.qbaf_py else 0,
             "max_topics":max(r["topics"] for r in points),"max_horizon":max(r["horizon"] for r in points),"max_active_observations":max(r["observations"] for r in points),
             "max_global_arguments":max(r["global_arguments"] for r in points),"max_global_edges":max(r["global_edges"] for r in points),"max_active_arguments":max(r["active_arguments"] for r in points),"max_active_edges":max(r["active_edges"] for r in points),
             "elapsed_study_seconds":elapsed,"scope":SCOPE}
    if not args.no_plots:
        from experiments.diagnostics.eum_scalability_plots import plot_all
        summary["figures"]=plot_all(out,rows,points,times,p)
    else: summary["figures"]=0
    write_json(out/"summary.json",summary)
    sources=[Path(__file__),source_path("eum.py"),Path(__file__).with_name("eum_structure.py"),Path(__file__).with_name("eum_scalability_plots.py")]
    write_json(out/"manifest.json",{"schema_version":1,"plan":p,"external_backend":args.qbaf_py,"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),"logical_cpus":os.cpu_count(),"timer":"perf_counter_ns, wall-clock milliseconds","sources":{f.name:sha256(f.read_bytes()).hexdigest() for f in sources},"scope":SCOPE,"artifacts_sha256":{f.relative_to(out).as_posix():sha256(f.read_bytes()).hexdigest() for f in out.rglob("*") if f.is_file()}})
    print(json.dumps(summary,indent=2)); print("Results:",out)


if __name__=="__main__":
    main()
