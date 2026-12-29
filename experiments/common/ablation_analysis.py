"""Exact factorial contrasts for verified PEN/NEP and PRESENT preferences.

No changes to the engine, scripted user, protocol, goals or replay formats.
All four binary components are explicit decompositions of existing settings.
Effects are descriptive finite-design contrasts, not population estimates.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json

from experiments.common.experiment_analysis import (verified_records, collapse_records, latest_complete,
                                 _write_csv, _write_json)
from experiments.common.experiment_design import canonical_json, digest

COMPONENTS = ("PEN", "NEP", "need_preference", "quality_preference")
DEPENDENCIES = {"minimal": (0, 0), "pen": (1, 0), "nep": (0, 1), "pen_nep": (1, 1)}
PREFERENCES = {"fixed": (0, 0), "eum": (1, 0), "quality": (0, 1), "full": (1, 1)}
BINARY = tuple(product((0, 1), repeat=len(COMPONENTS)))
TRIAL_METRICS = ("success", "moves", "presentation_words", "presentation_moves",
                 "check_moves", "repeat_checks", "remedial_presentations",
                 "active_pen_attacks", "active_nep_attacks")
TOPIC_METRICS = ("final_understanding", "final_threshold_reached", "first_threshold_time",
                 "same_check_positive_after_negative", "recovery_crossing")
EFFORT = ("moves", "presentation_words", "check_moves")
SCOPE = ("Descriptive complete 2^4 factorial contrasts within each exact scenario/script/"
         "parameter context. Need and quality factors affect PRESENT preference only. "
         "Shared EUM-based goals, corrective policy, scheduling and rubrics remain active. "
         "Scripted response histories are not human outcomes. No population inference.")


def factorial_blocks(cells):
    """Reject partial, duplicate or unsupported blocks rather than impute cells."""
    groups = {}
    for c in cells:
        config = c["config"]
        try:
            bits = DEPENDENCIES[config["observation_model"]] + PREFERENCES[config["condition"]]
        except KeyError as exc:
            raise ValueError("Ablation requires the four binary dependency/preference levels.") from exc
        ctx = {k:v for k,v in config.items() if k not in ("observation_model","condition")}
        key = canonical_json(ctx)
        block = groups.setdefault(key, {})
        if bits in block:
            raise ValueError("Duplicate factorial cell.")
        block[bits] = c
    if not groups:
        raise ValueError("No factorial blocks.")
    for key, block in sorted(groups.items()):
        if set(block) != set(BINARY):
            raise ValueError(f"Incomplete 2^4 factorial block: {key}; found {len(block)}/16 cells.")
        yield {"block_id":digest(json.loads(key)), "context":json.loads(key), "cells":block}


def metric_map(cell):
    m = cell["representative"]["metrics"]
    out = {("dialogue", "", k):m[k] for k in TRIAL_METRICS}
    for k in EFFORT:
        out["dialogue", "", k+"_successful"] = m[k] if m["success"] else None
    for topic in m["topics"]:
        for k in TOPIC_METRICS:
            value = (topic["first_recovery_crossing_time"] is not None
                     if topic["negative_observed"] else None) if k == "recovery_crossing" else topic[k]
            out["topic", topic["topic"], k] = value
    return {k: (None if v is None else Fraction(int(v)) if isinstance(v,bool)
                else Fraction(str(v))) for k,v in out.items()}


def _base(block):
    ctx = block["context"]
    return {"block_id":block["block_id"], "scenario":ctx["scenario"],
            "profile":ctx["profile"], "threshold":ctx["threshold"],
            "context_json":canonical_json(ctx)}


def _numeric(x):
    return None if x is None else float(x)


def factorial_contrasts(block):
    """For each nonempty subset S, difference of differences over S,
    separately at every fixed background. Average equally over the complete
    set of backgrounds. Missing endpoints propagate, including failed effort.
    """
    base = _base(block)
    cells = block["cells"]
    maps = {bits:metric_map(c) for bits,c in cells.items()}
    keys = sorted(maps[BINARY[0]])
    if any(set(m) != set(keys) for m in maps.values()):
        raise ValueError("Inconsistent metric or topic universe.")
    conditional, effects = [], []
    for order in range(1,len(COMPONENTS)+1):
        for chosen in combinations(range(len(COMPONENTS)),order):
            remaining = tuple(i for i in range(len(COMPONENTS)) if i not in chosen)
            name = ":".join(COMPONENTS[i] for i in chosen)
            by_metric = {k:[] for k in keys}
            for fixed in product((0,1), repeat=len(remaining)):
                background = {COMPONENTS[i]:v for i,v in zip(remaining,fixed)}
                participating = [b for b in BINARY if all(b[i]==v for i,v in zip(remaining,fixed))]
                signs = [(-1)**(order-sum(b[i] for i in chosen)) for b in participating]
                ids = [cells[b]["cell_id"] for b in participating]
                for scope,topic,metric in keys:
                    key = (scope,topic,metric)
                    values = [maps[b][key] for b in participating]
                    delta = (sum((sign*v for sign,v in zip(signs,values)),Fraction())
                             if all(v is not None for v in values) else None)
                    by_metric[key].append(delta)
                    conditional.append({**base,"effect":name,"order":order,
                        "background_json":canonical_json(background),"scope":scope,"topic":topic,
                        "metric":metric,"cell_ids_json":canonical_json(ids),
                        "signs_json":canonical_json(signs),
                        "values_exact_json":canonical_json([str(v) if v is not None else None for v in values]),
                        "contrast_exact":str(delta) if delta is not None else None,
                        "contrast":_numeric(delta)})
            for (scope,topic,metric), values in by_metric.items():
                valid = [v for v in values if v is not None]
                mean = sum(valid,Fraction())/len(values) if len(valid)==len(values) else None
                effects.append({**base,"effect":name,"order":order,"scope":scope,"topic":topic,
                                "metric":metric,"expected_backgrounds":len(values),
                                "defined_backgrounds":len(valid),
                                "mean_contrast_exact":str(mean) if mean is not None else None,
                                "mean_contrast":_numeric(mean)})
    return conditional,effects


def temporal_opportunities(cell):
    """Count eligible ordered opposite-type pairs even when an edge is disabled.

    This is derived from actual observations, not the configured user profile.
    A later positive can attack every earlier negative within its topic, and
    vice versa. Verify actual active edge counts against the declared bits.
    """
    record = cell["representative"]
    trace = record["formal_trace"]
    final = trace["turns"][-1] if trace["turns"] else trace["initial"]
    active = set(final["active"])
    attacks = {tuple(e) for e in final["attacks"]}
    obs = [o for o in trace["global"]["obs"] if o["argument"] in active]
    seen = defaultdict(lambda: {"positive":0,"negative":0})
    totals = {"PEN":0,"NEP":0}
    actual = {"PEN":0,"NEP":0}
    pairs = {"PEN":set(),"NEP":set()}
    for o in sorted(obs,key=lambda o:o["time"]):
        grade = o["kind"]
        if grade not in ("positive","negative"):
            continue
        opposite = "negative" if grade=="positive" else "positive"
        relation = "PEN" if grade=="positive" else "NEP"
        totals[relation] += seen[o["topic"]][opposite]
        seen[o["topic"]][grade] += 1
        pairs[relation].update((o["argument"],earlier["argument"]) for earlier in obs
                               if earlier["kind"]==opposite and earlier["topic"]==o["topic"]
                               and earlier["time"]<o["time"])
    bits = DEPENDENCIES[cell["config"]["observation_model"]]
    for name, enabled in zip(("PEN","NEP"),bits):
        actual[name] = len(pairs[name]&attacks)
        if len(pairs[name]) != totals[name] or actual[name] != totals[name]*enabled:
            raise ValueError("Active temporal relations disagree with declared dependency setting.")
        if actual[name] != record["metrics"]["active_"+name.lower()+"_attacks"]:
            raise ValueError("Active relation count disagrees with audited metrics.")
    return {"pen_opportunities":totals["PEN"],"nep_opportunities":totals["NEP"],
            "active_pen_attacks":actual["PEN"],"active_nep_attacks":actual["NEP"]}


def cell_rows(block):
    rows = []
    for bits,cell in sorted(block["cells"].items()):
        m=cell["representative"]["metrics"]
        rows.append({**_base(block),**dict(zip(COMPONENTS,bits)),
                     "cell_id":cell["cell_id"],"observation_model":cell["config"]["observation_model"],
                     "condition":cell["config"]["condition"],"status":m["status"],
                     **{k:m[k] for k in TRIAL_METRICS},
                     **temporal_opportunities(cell)})
    return rows


def _common_prefix(a,b):
    """Compare formal moves and observations, not treatment-dependent strengths."""
    left,right=(c["representative"]["formal_trace"]["turns"] for c in (a,b))
    n=0
    for x,y in zip(left,right):
        if x["move"]!=y["move"] or x["observations"]!=y["observations"]:
            break
        n+=1
    return n,left,right


def component_pair(block, component, a, b, background):
    """Diagnostics for one matched component contrast (off -> on)."""
    base = _base(block)
    events = []
    idx=COMPONENTS.index(component)
    bits=[]
    for cell in (a,b):
        cfg=cell["config"]
        ctx={k:v for k,v in cfg.items() if k not in ("observation_model","condition")}
        if ctx!=block["context"]:
            raise ValueError("Component pair has different resolved contexts.")
        bits.append(DEPENDENCIES[cfg["observation_model"]]+PREFERENCES[cfg["condition"]])
    if (bits[0][idx]!=0 or bits[1][idx]!=1 or
            any(bits[0][j]!=bits[1][j] for j in range(len(COMPONENTS)) if j!=idx) or
            background!={c:bits[0][j] for j,c in enumerate(COMPONENTS) if j!=idx}):
        raise ValueError("Component pair must toggle exactly one declared bit.")
    ma,mb=(c["representative"]["metrics"] for c in (a,b))
    n,left,right=_common_prefix(a,b)
    same=n==len(left)==len(right)
    opportunity_a,opportunity_b=map(temporal_opportunities,(a,b))
    pair_id=digest([component,a["cell_id"],b["cell_id"]])
    row={**base,"component":component,"pair_id":pair_id,
         "background_json":canonical_json(background),
         "cell_off":a["cell_id"],"cell_on":b["cell_id"],
         "status_off":ma["status"],"status_on":mb["status"],
         "same_formal_history":same,"common_prefix_moves":n,
         "first_different_or_missing_move":None if same else n+1,
         "move_off_json":canonical_json(left[n]["move"]) if n<len(left) else None,
         "move_on_json":canonical_json(right[n]["move"]) if n<len(right) else None,
         "success_difference":int(mb["success"])-int(ma["success"]),
         "moves_difference":mb["moves"]-ma["moves"],
         "presentation_words_difference":mb["presentation_words"]-ma["presentation_words"],
         "different_maximal_count_common_prefix":sum(
             x["strategy_decision"] is not None and
             x["strategy_decision"]["maximal_count"]!=y["strategy_decision"]["maximal_count"]
             for x,y in zip(left[:n],right[:n])),
         "matched_temporal_events":0}
    if component in ("PEN","NEP"):
        key=component.lower()+"_opportunities"
        row["opportunities_off"],row["opportunities_on"]=opportunity_a[key],opportunity_b[key]
        grade,opposite=("positive","negative") if component=="PEN" else ("negative","positive")
        prev=defaultdict(set)
        ta,tb=(c["representative"]["formal_trace"] for c in (a,b))
        for index,(x,y) in enumerate(zip(left[:n],right[:n])):
            # Export observations use matching formal prefixes and time points.
            for o in x["observations"]:
                topic=o["topic"]
                if (o["kind"]==grade and opposite in prev[topic]):
                    sa = ta["initial"] if index==0 else left[index-1]
                    sb = tb["initial"] if index==0 else right[index-1]
                    arg_a,arg_b=ta["global"]["und"][topic],tb["global"]["und"][topic]
                    before_a,before_b=Fraction(sa["strengths"][arg_a]),Fraction(sb["strengths"][arg_b])
                    after_a,after_b=Fraction(x["strengths"][arg_a]),Fraction(y["strengths"][arg_b])
                    events.append({**base,"pair_id":pair_id,"component":component,"topic":topic,
                                   "t":x["t"],"observation":grade,
                                   "understanding_before_off":str(before_a),
                                   "understanding_before_on":str(before_b),
                                   "understanding_after_off":str(after_a),
                                   "understanding_after_on":str(after_b),
                                   "after_difference_exact":str(after_b-after_a),
                                   "change_difference_exact":str((after_b-before_b)-(after_a-before_a)),
                                   "equal_pre_event_understanding":before_a==before_b})
                    row["matched_temporal_events"]+=1
            for o in x["observations"]:
                prev[o["topic"]].add(o["kind"])
    else:
        row["opportunities_off"]=row["opportunities_on"]=None
    return row,events


def component_pairs(block):
    """Direct one-bit contrasts and matched-prefix mechanism diagnostics.

    Once formal histories differ, subsequent states no longer represent the
    same observation intervention. Do not compare them as direct mechanisms.
    """
    pairs, events = [], []
    cells = block["cells"]
    for i,component in enumerate(COMPONENTS):
        for off in BINARY:
            if off[i]:
                continue
            on = tuple(1 if j==i else bit for j,bit in enumerate(off))
            background={c:off[j] for j,c in enumerate(COMPONENTS) if j!=i}
            row,temporal=component_pair(block,component,cells[off],cells[on],background)
            pairs.append(row)
            events.extend(temporal)
    return pairs,events


def analyze(source, output):
    source,out=Path(source).resolve(),Path(output).resolve()
    if out.is_relative_to(source) or out.exists():
        raise ValueError("Choose a new analysis directory outside the raw archive.")
    manifest,verification,records=verified_records(source)
    blocks=list(factorial_blocks(collapse_records(records)))
    cells,conditional,effects,pairs,events=[],[],[],[],[]
    for block in blocks:
        cells.extend(cell_rows(block))
        c,e=factorial_contrasts(block)
        conditional.extend(c);effects.extend(e)
        p,t=component_pairs(block)
        pairs.extend(p);events.extend(t)
    out.mkdir(parents=True,exist_ok=False)
    metadata={"schema_version":1,"scope":SCOPE,"source":str(source),"status":"writing",
              "source_manifest_digest":digest(manifest),"source_verification":verification,
              "analysis_source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "base_analysis_source_sha256":sha256(Path(__file__).with_name("experiment_analysis.py").read_bytes()).hexdigest()}
    _write_json(out/"ablation_manifest.json",metadata)
    try:
        for name,rows in (("ablation_cells",cells),("conditional_contrasts",conditional),
                          ("factorial_effects",effects),("component_pairs",pairs),("temporal_events",events)):
            _write_csv(out/(name+".csv"),rows,list(events[0]) if events else
                       ["block_id","scenario","profile","threshold","context_json","pair_id","component",
                        "topic","t","observation","understanding_before_off","understanding_before_on",
                        "understanding_after_off","understanding_after_on","after_difference_exact",
                        "change_difference_exact","equal_pre_event_understanding"])
        summary={"raw_trials":len(records),"unique_configurations":len(cells),"complete_blocks":len(blocks),
                 "outcomes":dict(Counter(c["status"] for c in cells)),"one_bit_pairs":len(pairs),
                 "matched_temporal_events":dict(Counter(e["component"] for e in events)),
                 "component_diagnostics":{
                     k:{"pairs":len([p for p in pairs if p["component"]==k]),
                        "changed_formal_history":sum(not p["same_formal_history"] for p in pairs if p["component"]==k),
                        "changed_success":sum(p["success_difference"]!=0 for p in pairs if p["component"]==k),
                        "different_maximal_count":sum(p["different_maximal_count_common_prefix"]>0 for p in pairs if p["component"]==k)}
                     for k in COMPONENTS},
                 "source_replay_verified":True,"scope":SCOPE}
        _write_json(out/"summary.json",summary)
        metadata["status"]="complete"
        metadata["files_sha256"]={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
                                  if p.name!="ablation_manifest.json"}
        _write_json(out/"ablation_manifest.json",metadata)
        return summary
    except Exception as exc:
        metadata.update(status="failed",failure=str(exc))
        _write_json(out/"ablation_manifest.json",metadata)
        raise


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,help="Complete factorial archive (default latest complete experiment)")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    source=args.experiment or latest_complete(root)
    out=args.output or root/"results"/"ablation_analysis"/source.name/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    print("Analyzing verified factorial experiment:",source,flush=True)
    print(json.dumps(analyze(source,out),indent=2))
    print("Ablation analysis:",out)


if __name__=="__main__":
    main()
