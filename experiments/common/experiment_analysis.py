"""Descriptive analysis of verified deterministic experiment archives.

The analysis is read-only with respect to the input archive. Contrasts match
all resolved fields except one specified factor. Technical reruns collapse
to one deterministic configuration; no participant-level inference is made.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import csv
import json
from pathlib import Path

from experiments.common.experiment_design import Trial, TrialConfig, SCORES, canonical_json, digest
from experiments.common.experiment_runner import verify_directory

ANALYSIS_SCHEMA = 1
SCOPE = ("Descriptive, deterministic computational experiments. One cell per unique resolved "
         "configuration; technical repetitions are not independent samples. Matched differences "
         "are conditional on the specified script and unchanged parameters. Internal EUM strengths "
         "are not independent measurements of human comprehension. No inferential tests.")
FACTORS = ("observation_model", "condition", "threshold", *SCORES,
           "budget", "max_attempts", "topic_order", "xai_backend", "qbaf_backend")
NUMERIC_FACTORS = frozenset(("threshold", *SCORES, "budget", "max_attempts"))
LEVEL_ORDER = {"observation_model": ("minimal", "pen", "nep", "pen_nep"),
               "condition": ("fixed", "eum", "quality", "full", "manuscript")}
TRIAL_METRICS = (
    "success", "terminal_goal", "goal_at_last_state", "well_formed",
    "formal_faithfulness", "moves", "user_moves", "explainer_moves",
    "compute_moves", "presentation_moves", "presentation_words", "check_moves",
    "repeat_checks", "remedial_presentations", "positive_observations",
    "negative_observations", "unclassified_answers", "active_pen_attacks",
    "active_nep_attacks",
)
TOPIC_METRICS = ("final_understanding", "final_threshold_reached", "first_threshold_time",
                 "negative_observed", "same_check_positive_after_negative",
                 "recovery_crossing", "first_recovery_crossing_time",
                 "checks", "positive_observations", "negative_observations", "unclassified_answers")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verified_records(source):
    """Use the original full verifier, then check the read snapshot's digests."""
    source = Path(source)
    manifest = _json(source/"manifest.json")
    report = verify_directory(source)
    if not report["verified"] or _json(source/"manifest.json") != manifest:
        raise ValueError("Source archive failed verification or changed during verification.")
    records = []
    for item in manifest["completed"]:
        record = _json(source/"runs"/(item["trial_id"]+".json"))
        if digest(record) != item["sha256"] or record["trial_id"] != item["trial_id"]:
            raise ValueError("Source run changed after verification.")
        records.append(record)
    if _json(source/"manifest.json") != manifest:
        raise ValueError("Source manifest changed after verification.")
    return manifest, report, records


def collapse_records(records):
    """Assert identical deterministic results across repetitions of each config."""
    groups = {}
    seen = set()
    for r in records:
        trial = Trial.from_dict(r["trial"])
        if trial.id != r["trial_id"] or trial.id in seen:
            raise ValueError("Unexpected or duplicate trial identity.")
        seen.add(trial.id)
        config = trial.config.as_dict()
        ident = digest(config)
        if ident not in groups:
            groups[ident] = {"cell_id":ident, "config":config, "representative":r,
                             "repetitions":[], "trial_ids":[]}
        group = groups[ident]
        old = group["representative"]
        for field in ("formal_trace", "metrics", "operation_evidence", "provenance"):
            if canonical_json(r[field]) != canonical_json(old[field]):
                raise ValueError(f"Technical repetitions differ for configuration {ident}: {field}.")
        group["repetitions"].append(trial.repetition)
        group["trial_ids"].append(trial.id)
    if not groups:
        raise ValueError("No experiment records.")
    for cell in groups.values():
        cell["repetitions"].sort()
        cell["trial_ids"].sort()
    return sorted(groups.values(), key=lambda c:canonical_json(c["config"]))


def _level_key(factor, value):
    if factor in NUMERIC_FACTORS:
        return Fraction(str(value))
    if factor in LEVEL_ORDER:
        return LEVEL_ORDER[factor].index(value)
    return str(value)


def matched_groups(cells, factor):
    if factor not in FACTORS:
        raise ValueError(f"Unsupported treatment factor: {factor}")
    groups = defaultdict(list)
    for cell in cells:
        context = {k:v for k,v in cell["config"].items() if k != factor}
        groups[canonical_json(context)].append(cell)
    for key in sorted(groups):
        levels = sorted(groups[key], key=lambda c:_level_key(factor,c["config"][factor]))
        if len(levels) >= 2:
            yield json.loads(key), levels


def matched_pairs(cells, factors=FACTORS):
    """Compare every pair of actual levels within each exact matching stratum.

    Scenario/profile are context variables, not treatment factors. The exact
    matching includes all other trial fields, including other varied factors.
    """
    for factor in factors:
        for context, levels in matched_groups(cells, factor):
            for a,b in combinations(levels,2):
                yield {"pair_id":digest([factor,a["cell_id"],b["cell_id"]]),
                       "factor":factor,"context":context,"a":a,"b":b}


def _metric_value(value):
    if value is None:
        return None
    if isinstance(value,bool):
        return Fraction(int(value))
    return Fraction(str(value))


def metric_difference(a,b):
    """Signed b-a; unavailable endpoints remain undefined, never zero-filled."""
    x,y = _metric_value(a),_metric_value(b)
    delta = y-x if x is not None and y is not None else None
    def number(q):
        return None if q is None else int(q) if q.denominator == 1 else float(q)
    return {"value_a":number(x),"value_b":number(y),"difference":number(delta),
            "difference_exact":None if delta is None else str(delta),
            "both_defined":delta is not None}


def _pair_base(pair):
    a,b = pair["a"],pair["b"]
    ctx=pair["context"]
    return {"pair_id":pair["pair_id"],"factor":pair["factor"],
            "level_a":a["config"][pair["factor"]],"level_b":b["config"][pair["factor"]],
            "scenario":ctx["scenario"],"profile":ctx["profile"],
            "context_json":canonical_json(ctx),"cell_a":a["cell_id"],"cell_b":b["cell_id"]}


def cell_rows(cells):
    rows = []
    for c in cells:
        m=c["representative"]["metrics"]
        rows.append({"cell_id":c["cell_id"],"technical_repetitions":len(c["repetitions"]),
                     "trial_ids_json":canonical_json(c["trial_ids"]),
                     **c["config"],"status":m["status"],
                     **{k:m[k] for k in TRIAL_METRICS},
                     "formal_audit_passed":m["formal_audit_passed"],"profile_valid":m["profile_valid"],
                     "normative_global_eum":m["normative_global_eum"],
                     "topics_reaching_threshold":sum(t["final_threshold_reached"] for t in m["topics"]),
                     "topics":len(m["topics"])})
    return rows


def pair_rows(pairs):
    """Wide overview plus trial- and topic-level long-form matched metrics."""
    overview, trial_rows, topic_rows = [], [], []
    for pair in pairs:
        base=_pair_base(pair)
        a,b = (pair[k]["representative"]["metrics"] for k in ("a","b"))
        both = a["success"] and b["success"]
        overview.append({**base,"status_a":a["status"],"status_b":b["status"],
                         "success_a":a["success"],"success_b":b["success"],
                         "success_difference":int(b["success"])-int(a["success"]),
                         "moves_a":a["moves"],"moves_b":b["moves"],
                         "moves_difference":b["moves"]-a["moves"],
                         "both_success":both,
                         "moves_difference_both_success":b["moves"]-a["moves"] if both else None})
        for metric in TRIAL_METRICS:
            trial_rows.append({**base,"metric":metric,**metric_difference(a[metric],b[metric])})
        # Effort for successful dialogues only; retain ALL-outcome effort above.
        for metric in ("moves","presentation_words","check_moves"):
            trial_rows.append({**base,"metric":metric+"_both_success",
                               **metric_difference(a[metric] if both else None,b[metric] if both else None)})
        aa={t["topic"]:t for t in a["topics"]}
        bb={t["topic"]:t for t in b["topics"]}
        if aa.keys()!=bb.keys():
            raise ValueError("Matched task has inconsistent topic sets.")
        for topic in sorted(aa):
            x,y=aa[topic],bb[topic]
            for metric in TOPIC_METRICS:
                if metric=="recovery_crossing":
                    values=[t["first_recovery_crossing_time"] is not None if t["negative_observed"]
                            else None for t in (x,y)]
                else:
                    values=[x[metric],y[metric]]
                topic_rows.append({**base,"topic":topic,"metric":metric,
                                   **metric_difference(*values)})
    return overview,trial_rows,topic_rows


def trajectory_rows(cell):
    """One exact EUM K/U/N strength per actual recorded state and topic."""
    r=cell["representative"]
    trace=r["formal_trace"]
    initial=trace["initial"]
    turns=trace["turns"]
    mappings=trace["global"]
    for i,state in enumerate([initial,*turns]):
        move=state.get("move") or {}
        observations=state.get("observations",[])
        for topic in sorted(mappings["und"]):
            observed=sorted(o["kind"] for o in observations if o["topic"]==topic)
            for role,key in (("knowledge","know"),("understanding","und"),("need","need")):
                arg=mappings[key][topic]
                strength=Fraction(state["strengths"][arg])
                yield {"cell_id":cell["cell_id"],"scenario":cell["config"]["scenario"],
                       "profile":cell["config"]["profile"],"condition":cell["config"]["condition"],
                       "observation_model":cell["config"]["observation_model"],"t":i,"topic":topic,
                       "role":role,"argument_id":arg,"exact_strength":str(strength),
                       "strength":float(strength),"threshold":float(Fraction(cell["config"]["threshold"])),
                       "move_agent":move.get("agent"),"move_kind":move.get("kind"),
                       "observations":";".join(observed),"status":r["metrics"]["status"]}


def sensitivity_groups(cells):
    """Sweep one numeric parameter, holding every other configuration fixed."""
    for factor in FACTORS:
        if factor in NUMERIC_FACTORS:
            for ctx,levels in matched_groups(cells,factor):
                yield {"sweep_id":digest([factor,ctx]),"factor":factor,"context":ctx,"levels":levels}


def sensitivity_rows(groups):
    rows=[]
    for group in groups:
        for c in group["levels"]:
            m=c["representative"]["metrics"]
            for t in m["topics"]:
                rows.append({"sweep_id":group["sweep_id"],"factor":group["factor"],
                             "context_json":canonical_json(group["context"]),
                             "scenario":c["config"]["scenario"],"profile":c["config"]["profile"],
                             "level":c["config"][group["factor"]],
                             "numeric_level":float(Fraction(str(c["config"][group["factor"]]))),
                             "cell_id":c["cell_id"],"topic":t["topic"],
                             "status":m["status"],"success":m["success"],"moves":m["moves"],
                             "estimated_understanding":float(Fraction(t["final_understanding"])),
                             "threshold":float(Fraction(t["threshold"])),
                             "final_threshold_reached":t["final_threshold_reached"]})
    return rows


def _write_csv(path, rows, empty_fields):
    rows=list(rows)
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def latex_escape(value):
    if value is None: return "--"
    symbols={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#",
             "_":r"\_\allowbreak{}","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}"}
    return "".join(symbols.get(c,c) for c in str(value))


def _latex_table(path,headers,rows,alignment,caption,label):
    # A standalone LaTeX table fragment; requires booktabs and longtable.
    heading=" & ".join(latex_escape(h) for h in headers)+r" \\"
    lines=[r"\begin{longtable}{"+alignment+"}",r"\caption{"+latex_escape(caption)+r"}\label{"+label+r"} \\",
           r"\toprule",heading,r"\midrule",r"\endfirsthead",
           r"\toprule",heading,r"\midrule",r"\endhead",r"\bottomrule",r"\endlastfoot"]
    for row in rows:
        lines.append(" & ".join(latex_escape(v) for v in row)+r" \\")
    lines.append(r"\end{longtable}")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def _publish_tables(out,cells,overview):
    rows=cell_rows(cells)
    # Cells have a stable configuration ID; include only varies fields in the
    # compact LaTeX table, with complete resolved config in CSV.
    varied=[k for k in rows[0] if k in TrialConfig().as_dict() and len({r[k] for r in rows})>1]
    varied=["scenario","profile"]+[k for k in varied if k not in ("scenario","profile")]
    # Use short IDs to avoid wide tables for high-dimensional designs.
    settings=lambda r:"; ".join(k+"="+str(r[k]) for k in varied)
    _latex_table(out/"outcomes.tex",["Cell","Varied settings","Outcome","Moves","Checks"],
                 [(r["cell_id"][:8],settings(r),r["status"],r["moves"],r["check_moves"]) for r in rows],
                 r"lp{0.42\linewidth}lrr",
                 "Deterministic dialogue outcomes (one cell per configuration). Complete settings are in cells.csv.","tab:experiment-outcomes")
    _latex_table(out/"matched_contrasts.tex",["Factor","Levels A to B","Matched context","Outcome A to B","Moves B-A"],
                 [(r["factor"],str(r["level_a"])+" to "+str(r["level_b"]),
                   r["scenario"]+", "+r["profile"]+"; "+r["pair_id"][:8],
                   r["status_a"]+" to "+r["status_b"],r["moves_difference"]) for r in overview],
                 r"lp{0.15\linewidth}p{0.30\linewidth}lr",
                 "Matched one-factor contrasts. Move differences include all outcomes; consult matched_pairs.csv for both-success effort.","tab:matched-contrasts")


def _sources():
    names=("experiment_analysis.py","experiment_plots.py")
    root=Path(__file__).parent
    return {n:sha256((root/n).read_text(encoding="utf-8").encode("utf-8")).hexdigest() for n in names}


def analyze(source, output, *, plots=True, max_plots=8, factors=FACTORS):
    """Verify source before writing a separate, versioned analysis directory."""
    if type(max_plots) is not int or not 0<=max_plots<=64:
        raise ValueError("max_plots must be an integer in [0,64].")
    if len(set(factors))!=len(factors) or any(f not in FACTORS for f in factors):
        raise ValueError("Invalid or duplicate analysis factor.")
    source,out=Path(source).resolve(),Path(output).resolve()
    if out.is_relative_to(source):
        raise ValueError("Analysis output must be outside the raw experiment directory.")
    if out.exists():
        raise FileExistsError(out)
    if plots and max_plots:
        try:
            from experiments.common.experiment_plots import render_plots
            import matplotlib
        except ImportError as exc:
            raise RuntimeError("Matplotlib is required for plots. Install it or use --no-plots.") from exc
    manifest,verification,records=verified_records(source)
    cells=collapse_records(records)
    pairs=list(matched_pairs(cells,factors))
    sweeps=[g for g in sensitivity_groups(cells) if g["factor"] in factors]
    overview,trial_rows,topic_rows=pair_rows(pairs)
    out.mkdir(parents=True,exist_ok=False)
    metadata={"schema_version":ANALYSIS_SCHEMA,"status":"running","scope":SCOPE,
              "source":str(source),"source_manifest_digest":digest(manifest),
              "source_records":manifest["completed"],"source_verification":verification,
              "analysis_source_sha256":_sources(),"factors":list(factors),
              "plots_requested":plots,"max_plots":max_plots}
    _write_json(out/"analysis_manifest.json",metadata)
    try:
        pair_fields=["pair_id","factor","level_a","level_b","scenario","profile","context_json","cell_a","cell_b"]
        value_fields=["value_a","value_b","difference","difference_exact","both_defined"]
        _write_csv(out/"cells.csv",cell_rows(cells),[])
        _write_csv(out/"matched_pairs.csv",overview,pair_fields+[
            "status_a","status_b","success_a","success_b","success_difference","moves_a","moves_b",
            "moves_difference","both_success","moves_difference_both_success"])
        _write_csv(out/"trial_contrasts.csv",trial_rows,pair_fields+["metric"]+value_fields)
        _write_csv(out/"topic_contrasts.csv",topic_rows,pair_fields+["topic","metric"]+value_fields)
        _write_csv(out/"strength_trajectories.csv",(r for c in cells for r in trajectory_rows(c)),[])
        _write_csv(out/"parameter_sensitivity.csv",sensitivity_rows(sweeps),[
            "sweep_id","factor","context_json","scenario","profile","level","numeric_level",
            "cell_id","topic","status","success","moves","estimated_understanding","threshold",
            "final_threshold_reached"])
        _publish_tables(out,cells,overview)
        figures=[]
        if plots and max_plots:
            figures=render_plots(out,pairs,sweeps,max_plots)
            metadata["matplotlib_version"]=matplotlib.__version__
        _write_json(out/"figure_index.json",figures)
        summary={"raw_trials":len(records),"unique_configurations":len(cells),
                 "outcomes":dict(Counter(c["representative"]["metrics"]["status"] for c in cells)),
                 "matched_pairs":len(pairs),"pairs_by_factor":dict(Counter(p["factor"] for p in pairs)),
                 "numeric_sweeps":len(sweeps),"figures":len(figures),
                 "source_replay_verified":True,"scope":SCOPE}
        _write_json(out/"summary.json",summary)
        metadata["status"]="complete"
        metadata["files_sha256"]={p.relative_to(out).as_posix():sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(out.rglob("*")) if p.is_file() and p.name!="analysis_manifest.json"}
        _write_json(out/"analysis_manifest.json",metadata)
        return summary
    except Exception as exc:
        metadata.update(status="failed",failure={"type":type(exc).__name__,"message":str(exc)})
        _write_json(out/"analysis_manifest.json",metadata)
        raise


def latest_complete(root):
    candidates=[]
    for p in (root/"results"/"experiments").glob("*/manifest.json"):
        if _json(p).get("status")=="complete":
            candidates.append(p.parent)
    if not candidates:
        raise FileNotFoundError("No complete experiment archive. Run run_experiments.py first.")
    return max(candidates,key=lambda p:(p.stat().st_mtime,p.name))


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,help="Complete raw experiment directory (default: latest complete)")
    parser.add_argument("--output",type=Path,help="New analysis directory")
    parser.add_argument("--factor",action="append",choices=FACTORS,help="Restrict contrasts to this factor (repeatable)")
    parser.add_argument("--no-plots",action="store_true")
    parser.add_argument("--max-plots",type=int,default=8,help="Maximum total figures, 0 to 64")
    args=parser.parse_args()
    source=args.experiment or latest_complete(root)
    out=args.output or root/"results"/"analysis"/source.name/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    print("Analyzing verified experiment:",source,flush=True)
    print(json.dumps(analyze(source,out,plots=not args.no_plots,max_plots=args.max_plots,
                             factors=tuple(args.factor) if args.factor else FACTORS),indent=2))
    print("Analysis:",out)


if __name__=="__main__":
    main()
