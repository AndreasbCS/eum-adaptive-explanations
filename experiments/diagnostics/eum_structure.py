"""Controlled generated-EUM study, independent of dialogue and scenario code.

Uses the production constructor and exact DF-QuAD, with a second closed-form
per-topic evaluator and independent edge counts. The histories are synthetic
EUM activation sequences, not claims of legal dialogue traces or human learning.
"""
from __future__ import annotations

from adaptive_explanations.compatibility.sources import pinned
from adaptive_explanations.compatibility.sources import source_path
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from math import isclose, prod
from pathlib import Path
import platform
import time

from adaptive_explanations.core.eum import (Observation, ObservationType, OBSERVATION_MODELS,
                  dfquad, full_minimal_eum, qbaf_py_dfquad)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "configs/eum_studies/structural.json"
SCOPE = ("Deterministic generated inclusion-minimal EUMs and experimental dependency "
         "profiles; synthetic observation activations, not legal dialogue traces, human "
         "understanding, or global goal attainment. Exact checks are finite implementation "
         "conformance tests, not proofs. Threshold coverage is an internal diagnostic. "
         "Timings are descriptive single-run measurements, not a scalability benchmark.")
# Guard both global materialization and growth in exact rational denominators.
MAX_ARGUMENTS = 50_000
MAX_EDGES = 200_000
MAX_EVENTS = 24
SYMBOLS = {"R": ObservationType.REQUEST, "P": ObservationType.POSITIVE,
           "N": ObservationType.NEGATIVE, "D": ObservationType.DEMONSTRATE}
HISTORIES = {"negative_positive": "NPPP", "positive_negative": "PNNN",
             "alternating": "NPNPNP", "positive_only": "PPPPPP",
             "negative_only": "NNNNNN", "mixed_evidence": "RNDPPNPD"}
DEPENDENCIES = ("KU", "UN", "RN", "PU", "NU", "DK", "PEN", "NEP")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, rows):
    require(bool(rows), f"Empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probability(x):
    require(isinstance(x, (str, int, float)) and not isinstance(x, bool), "Expected a probability")
    q = Fraction(str(x))
    require(0 <= q <= 1, "Probability outside [0,1]")
    # Prevent pathological denominator sizes in generated exact histories.
    require(q.denominator <= 10_000, "Study probabilities require denominators <= 10000")
    return q


def positive_int(x):
    require(type(x) is int and x > 0, "Expected a positive integer")
    return x


def count_edges(c, h, profile):
    """Independent count of mandatory global edges for total maps on 1..h."""
    require(profile in OBSERVATION_MODELS, "Unknown profile")
    pair_count = c * h * (h - 1) // 2
    return {"KU": c, "UN": c, **{d: c*h for d in ("RN", "PU", "NU", "DK")},
            "PEN": pair_count if profile in ("pen", "pen_nep") else 0,
            "NEP": pair_count if profile in ("nep", "pen_nep") else 0}


def check_size(c, h, profile):
    positive_int(c); positive_int(h)
    require(c*(3+4*h) <= MAX_ARGUMENTS and sum(count_edges(c,h,profile).values()) <= MAX_EDGES,
            f"Requested graph exceeds study resource guard: topics={c}, horizon={h}, profile={profile}")


def normalize_plan(raw):
    expected = {"schema_version", "topic_counts", "horizons", "fixed_topic_count", "fixed_horizon",
                "distribution_topics", "distribution_horizon", "distribution_events", "profiles",
                "priors", "weights", "weight_levels", "threshold"}
    require(isinstance(raw, dict) and set(raw) == expected and raw["schema_version"] == 1,
            "Invalid structural plan schema/fields")
    p = dict(raw)
    for key in ("topic_counts", "horizons"):
        require(isinstance(p[key], list) and p[key], f"Empty {key}")
        p[key] = sorted({positive_int(x) for x in p[key]})
    for key in ("fixed_topic_count", "fixed_horizon", "distribution_topics", "distribution_horizon", "distribution_events"):
        positive_int(p[key])
    require(p["fixed_horizon"] >= 4 and p["distribution_horizon"] >= p["distribution_events"], "Insufficient horizon")
    require(2 <= p["distribution_topics"] <= 10 and p["distribution_events"] <= 20, "Distribution requires 2..10 topics and <=20 activations")
    require(isinstance(p["profiles"], list) and p["profiles"] and set(p["profiles"]) <= set(OBSERVATION_MODELS), "Invalid profiles")
    p["profiles"] = [x for x in OBSERVATION_MODELS if x in p["profiles"]]
    for key, names in (("priors", {"K", "U", "N"}), ("weights", {k.value for k in ObservationType})):
        require(isinstance(p[key], dict) and set(p[key]) == names, f"Invalid {key} keys")
        p[key] = {k: str(probability(v)) for k,v in sorted(p[key].items())}
    require(isinstance(p["weight_levels"], list) and 2 <= len(p["weight_levels"]) <= 11, "Need 2..11 weight levels")
    p["weight_levels"] = [str(x) for x in sorted({probability(x) for x in p["weight_levels"]})]
    require(len(p["weight_levels"]) >= 2, "Need at least two distinct weight levels")
    p["threshold"] = str(probability(p["threshold"]))
    for profile in p["profiles"]:
        for c,h in ([(c,p["fixed_horizon"]) for c in p["topic_counts"]] +
                    [(p["fixed_topic_count"],h) for h in p["horizons"]] +
                    [(p["distribution_topics"],p["distribution_horizon"])]):
            check_size(c,h,profile)
    return p


@dataclass(frozen=True)
class Case:
    family: str
    label: str
    topics: int
    horizon: int
    profile: str
    history: tuple[Observation, ...]
    priors: dict
    weights: dict
    threshold: str

    def as_dict(self):
        return {"family": self.family, "label": self.label, "topics": self.topics,
                "horizon": self.horizon, "profile": self.profile, "priors": self.priors,
                "weights": self.weights, "threshold": self.threshold,
                "history": [[o.kind.value,o.topic,o.time] for o in self.history]}

    @property
    def id(self):
        return digest(self.as_dict())[:20]


def topic_names(n):
    return tuple(f"c{i:03d}" for i in range(1,n+1))


def history(symbols, c=1, distributed=False):
    names = topic_names(c)
    return tuple(Observation(SYMBOLS[s], names[i % c if distributed else 0], i+1) for i,s in enumerate(symbols))


def design(raw):
    p = normalize_plan(raw)
    cases = []
    for profile in p["profiles"]:
        def add(family,label,c,h,events,weights=None):
            cases.append(Case(family,label,c,h,profile,events,p["priors"],weights or p["weights"],p["threshold"]))
        # Equal relevant history on every size, including horizon=1.
        for c in p["topic_counts"]:
            add("topics", "NPRD", c,p["fixed_horizon"],history("NPRD"))
        for h in p["horizons"]:
            # Include all horizons in shape check; history is fixed at one event.
            add("horizon", "P",p["fixed_topic_count"],h,history("P"))
        # Separate horizon invariance of temporal attacks using >=4 slots.
        for h in p["horizons"]:
            if h >= 4:
                add("horizon_temporal", "NPRD",p["fixed_topic_count"],h,history("NPRD"))
        # Matched global size and observation sequence, differing assignment only.
        # Rotate evidence kinds on each pass through the topics; avoid the
        # confound of a periodic stream assigning one kind exclusively to a topic.
        c = p["distribution_topics"]
        symbols = "".join("NPRD"[(i//c+i%c)%4] for i in range(p["distribution_events"]))
        for label in ("local", "distributed"):
            add("distribution", label,p["distribution_topics"],p["distribution_horizon"],
                history(symbols,p["distribution_topics"],label=="distributed"))
        for label,symbols in HISTORIES.items():
            add("history",label,1,len(symbols),history(symbols))
        # Small matched two-factor diagnostic, isolated from scenario/strategy.
        for label,symbols in (("negative_positive","NP"),("positive_negative","PN")):
            for wp in p["weight_levels"]:
                for wn in p["weight_levels"]:
                    add("weights",label,1,2,history(symbols),dict(p["weights"],positive=wp,negative=wn))
    require(len({c.id for c in cases})==len(cases), "Duplicate case identifiers")
    return cases


def active_counts(c, events, profile):
    counts = Counter(o.kind for o in events)
    return {"KU": c, "UN": c, "RN": counts[ObservationType.REQUEST],
            "PU": counts[ObservationType.POSITIVE], "NU": counts[ObservationType.NEGATIVE],
            "DK": counts[ObservationType.DEMONSTRATE],
            "PEN": sum(a.kind==ObservationType.POSITIVE and b.kind==ObservationType.NEGATIVE
                       and a.topic==b.topic and a.time>b.time for a in events for b in events)
                   if profile in ("pen","pen_nep") else 0,
            "NEP": sum(a.kind==ObservationType.NEGATIVE and b.kind==ObservationType.POSITIVE
                       and a.topic==b.topic and a.time>b.time for a in events for b in events)
                   if profile in ("nep","pen_nep") else 0}


def independent_strengths(names, events, priors, weights, profile):
    """Direct per-topic oracle; does not use QBAF relations or dfquad()."""
    p = {k: Fraction(v) for k,v in priors.items()}
    w = {ObservationType(k): Fraction(v) for k,v in weights.items()}
    result = {}
    for c in names:
        strength = {}
        for o in sorted((o for o in events if o.topic==c),key=lambda o:o.time,reverse=True):
            later = [s for q,s in strength.items() if q.time>o.time and
                     ((o.kind==ObservationType.NEGATIVE and q.kind==ObservationType.POSITIVE and profile in ("pen","pen_nep")) or
                      (o.kind==ObservationType.POSITIVE and q.kind==ObservationType.NEGATIVE and profile in ("nep","pen_nep")))]
            strength[o] = w[o.kind]*prod(1-s for s in later)
        surv = lambda kind: prod(1-s for o,s in strength.items() if o.kind==kind)
        k = 1-(1-p["K"])*surv(ObservationType.DEMONSTRATE)
        delta = surv(ObservationType.NEGATIVE)-(1-k)*surv(ObservationType.POSITIVE)
        u = p["U"]+(1-p["U"])*delta if delta>=0 else p["U"]*(1+delta)
        delta = (1-u)-surv(ObservationType.REQUEST)
        n = p["N"]+(1-p["N"])*delta if delta>=0 else p["N"]*(1+delta)
        result.update({f"K:{c}":k, f"U:{c}":u, f"N:{c}":n})
        result.update({f"obs:{o.kind.value}:{c}:{o.time}":s for o,s in strength.items()})
    return result


def validate_graph(model, counts, arguments):
    q = model.q
    require(len(q.arguments)==arguments, "Independent argument count disagrees")
    require(not q.attacks & q.supports, "Attack/support overlap")
    require(len(q.topological_order())==arguments, "Graph not acyclic")
    require(model.conforms_to_profile(), "Declared profile violation")
    expected = model.required_relations(model.dependency_profile)
    require((q.attacks,q.supports)==expected, "Graph not inclusion-minimal for declared profile")
    enabled = {d: (model.dependency_edges[d] & (q.attacks if d in ("UN","NU","PEN","NEP") else q.supports)) for d in DEPENDENCIES}
    require({d:len(v) for d,v in enabled.items()}==counts, "Independent dependency counts disagree")
    # Check endpoints across topics using the mappings (not parsed names).
    owner = {x:c for m in (model.know,model.und,model.need) for c,x in m.items()}
    owner.update({x:o.topic for o,x in model.obs.items()})
    require(set(owner)==q.arguments, "Unmapped arguments")
    require(all(owner[a]==owner[b] for a,b in q.attacks|q.supports), "Unexpected inter-topic edge")
    return model.is_eum()


def evaluate(case, external=False):
    check_size(case.topics,case.horizon,case.profile)
    names=topic_names(case.topics)
    events=case.history
    require(len(events)<=MAX_EVENTS and len({o.time for o in events})==len(events)
            and tuple(sorted(o.time for o in events))==tuple(o.time for o in events)
            and all(o.topic in names and 1<=o.time<=case.horizon for o in events), "Invalid bounded activation history")
    # Limit mixed histories even when custom cases are constructed by a caller.
    require(all(sum(o.kind in (ObservationType.POSITIVE,ObservationType.NEGATIVE) and o.topic==c for o in events)<=12 for c in names),
            "Study guards exact arithmetic to <=12 signed observations per topic")
    begin=time.perf_counter()
    G=full_minimal_eum(names,range(1,case.horizon+1),priors=case.priors,
                       weights={ObservationType(k):v for k,v in case.weights.items()},observation_model=case.profile)
    construction=time.perf_counter()-begin
    global_counts=count_edges(case.topics,case.horizon,case.profile)
    global_normative=validate_graph(G,global_counts,case.topics*(3+4*case.horizon))
    initial=frozenset(G.know.values())|frozenset(G.und.values())|frozenset(G.need.values())
    M=G.initial(initial)
    rows=[]; strengths=[]; observation_strengths=[]; timings=[]
    for step in range(len(events)+1):
        t0=time.perf_counter()
        if step:
            M=G.apply(M,(events[step-1],))
        induction=time.perf_counter()-t0
        prefix=events[:step]
        active=initial|{G.obs[o] for o in prefix}
        require(M==G.induce(active), "Sequential activation differs from direct induction")
        counts=active_counts(case.topics,prefix,case.profile)
        normative=validate_graph(M,counts,len(active))
        t0=time.perf_counter()
        value=dfquad(M.q)
        semantics=time.perf_counter()-t0
        require(value==independent_strengths(names,prefix,case.priors,case.weights,case.profile), "Independent exact oracle disagrees")
        error=None
        if external:
            ext=qbaf_py_dfquad(M.q)
            require(set(ext)==set(value), "External backend argument mismatch")
            error=max(abs(float(v)-ext[a]) for a,v in value.items())
            require(all(isclose(float(v),ext[a],rel_tol=0,abs_tol=1e-10) for a,v in value.items()),"External DF-QuAD mismatch")
        for c in names:
            k,u,n=(value[f"{a}:{c}"] for a in ("K","U","N"))
            strengths.append({"case_id":case.id,"step":step,"topic":c,"K":str(k),"U":str(u),"N":str(n)})
        for event in prefix:
            observation_strengths.append({"case_id":case.id,"step":step,"topic":event.topic,
                                          "observation_time":event.time,"kind":event.kind.value,
                                          "base":str(G.q.base[G.obs[event]]),"strength":str(value[G.obs[event]])})
        u=[value[G.und[c]] for c in names]
        o=events[step-1] if step else None
        rows.append({"case_id":case.id,"step":step,"observation":o.kind.value if o else "", "observation_topic":o.topic if o else "",
                     "active_arguments":len(active),"active_attacks":len(M.q.attacks),"active_supports":len(M.q.supports),
                     **counts,"normative_eum":normative,"mean_U":str(sum(u)/len(u)),"min_U":str(min(u)),
                     "topics_at_threshold":sum(v>=Fraction(case.threshold) for v in u),"all_topics_at_threshold":all(v>=Fraction(case.threshold) for v in u)})
        timings.append({"case_id":case.id,"step":step,"construction_seconds":construction if step==0 else None,
                        "induction_seconds":induction,"dfquad_seconds":semantics,"external_max_abs_error":error})
    require(G.apply(G.initial(initial),events)==M, "Batch and sequential application disagree")
    require(G.apply(M,events)==M, "Repeat activation not idempotent")
    meta={"case_id":case.id,"family":case.family,"label":case.label,"profile":case.profile,"topics":case.topics,
          "horizon":case.horizon,"events":len(events),"global_arguments":len(G.q.arguments),"global_attacks":len(G.q.attacks),
          "global_supports":len(G.q.supports),**global_counts,"global_normative_eum":global_normative,
          "weight_positive":case.weights["positive"],"weight_negative":case.weights["negative"],"threshold":case.threshold}
    return meta,rows,strengths,observation_strengths,timings


def cross_case_audit(cases,rows,scores):
    """Matched size invariance and noninterference; exact equality, no tolerance."""
    by_case={c["case_id"]:c for c in cases}
    by_score={(r["case_id"],r["step"],r["topic"]):(r["K"],r["U"],r["N"]) for r in scores}
    groups={}
    isolation=0
    for r in rows:
        c=by_case[r["case_id"]]
        if c["family"] not in ("topics","horizon","horizon_temporal"):
            continue
        key=(c["family"],c["profile"],r["step"])
        groups.setdefault(key,[]).append(by_score[(r["case_id"],r["step"],"c001")])
        for t in topic_names(c["topics"])[1:]:
            require(by_score[(r["case_id"],r["step"],t)]==by_score[(r["case_id"],0,t)],"Unrelated topic changed")
            isolation+=1
    for k,values in groups.items():
        require(len(set(values))==1,f"Matched size invariance failed: {k}")
    return {"size_invariance_groups":len(groups),"matched_size_comparisons":sum(len(v)-1 for v in groups.values()),
            "unrelated_topic_comparisons":isolation}


def provenance():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),source_path("eum.py"))}


def run(plan,external=False,progress=False):
    cases=[]; rows=[]; scores=[]; observations=[]; times=[]
    specs=design(plan)
    if external:
        require(importlib.util.find_spec("qbaf") is not None,"QBAF-Py explicitly requested but unavailable")
    for i,case in enumerate(specs,1):
        meta,r,s,o,t=evaluate(case,external)
        cases.append(meta); rows.extend(r); scores.extend(s); observations.extend(o); times.extend(t)
        if progress and (i==1 or i%25==0 or i==len(specs)):
            print(f"[{i}/{len(specs)}] {case.family}: {case.profile}, c={case.topics}, h={case.horizon}",flush=True)
    audit=cross_case_audit(cases,rows,scores)
    data={"cases":cases,"prefixes":rows,"strengths":scores,"observation_strengths":observations}
    summary={"cases":len(cases),"prefixes_checked":len(rows),"topic_strength_records":len(scores),"observation_strength_records":len(observations),
             "independent_oracle_passes":len(rows),"profile_and_graph_checks_passed":len(cases)+len(rows),
             "cases_by_family":dict(Counter(c["family"] for c in cases)),
             "global_arguments_max":max(c["global_arguments"] for c in cases),
             "global_edges_max":max(c["global_attacks"]+c["global_supports"] for c in cases),
             "active_arguments_max":max(r["active_arguments"] for r in rows),
             "external_backend_checks":len(rows) if external else 0,
             **audit,"scope":SCOPE}
    return data,times,summary


def verify(folder,external=None):
    folder=Path(folder)
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    require(manifest["sources"]==provenance() or pinned("structure", manifest["sources"], provenance()),"Source fingerprints differ from recorded study")
    saved=json.loads((folder/"records.json").read_text(encoding="utf-8"))
    require(digest(saved)==manifest["records_sha256"],"Stored records digest differs")
    expected_external=manifest["external_backend"] if external is None else external
    fresh,_,_=run(manifest["plan"],expected_external,progress=True)
    require(fresh==saved,"Generated record replay mismatch")
    # Also verify the CSVs and PDFs/PNGs have not been altered.
    for name,value in manifest["artifacts_sha256"].items():
        require(sha256((folder/name).read_bytes()).hexdigest()==value,f"Artifact checksum mismatch: {name}")
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=DEFAULT_PLAN)
    parser.add_argument("--output",type=Path,default=ROOT/"results/eum_structure")
    parser.add_argument("--qbaf-py",action="store_true",help="Also compare all induced strengths to QBAF-Py; no fallback")
    parser.add_argument("--verify",type=Path,help="Recompute exact records and verify saved artifact hashes")
    parser.add_argument("--no-plots",action="store_true",help="Only produce numerical records")
    args=parser.parse_args(argv)
    if args.verify:
        verify(args.verify)
        print("PASS: exact generated-EUM replay and artifact checksums")
        return
    plan=normalize_plan(json.loads(args.plan.read_text(encoding="utf-8")))
    data,times,summary=run(plan,args.qbaf_py,progress=True)
    out=args.output/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"records.json",data)
    for name,rows in data.items():
        write_csv(out/(name+".csv"),rows)
    write_csv(out/"timings.csv",times)
    if not args.no_plots:
        from experiments.diagnostics.eum_structure_plots import plot_all
        summary["figures"]=plot_all(out,data,plan)
    else:
        summary["figures"]=0
    write_json(out/"summary.json",summary)
    plot_source=Path(__file__).with_name("eum_structure_plots.py")
    write_json(out/"manifest.json",{"schema_version":1,"plan":plan,"scope":SCOPE,"sources":provenance(),
                                    "plot_source_sha256":sha256(plot_source.read_bytes()).hexdigest(),
                                    "python":platform.python_version(),"platform":platform.platform(),
                                    "external_backend":args.qbaf_py,"records_sha256":digest(data),
                                    "artifacts_sha256":{p.relative_to(out).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file()}})
    print(json.dumps(summary,indent=2)); print("Results:",out)


if __name__=="__main__":
    main()
