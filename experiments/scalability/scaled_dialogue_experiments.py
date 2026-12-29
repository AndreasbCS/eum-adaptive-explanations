"""Prospectively fixed dense generated-dialogue study; no LLM or human data."""
from __future__ import annotations
from adaptive_explanations.compatibility.sources import source_path
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from experiments.scalability.scaled_dialogue import Config, STRATEGIES, PROFILES, simulate
from experiments.scalability.scaled_dialogue_reference import verify
from experiments.diagnostics.eum_structure import ROOT, require, write_json

PLAN=ROOT/'configs/experiments/scaled_dialogues.json'
SCOPE=("Fixture-specific exact quotient, not general engine scalability. Generated single-literal topic claims, one shared frozen operation, front-loaded opens, fixed positive/negative assessment sequence per topic. "
       "Stochastic users supply exogenous Bernoulli grades; responses do not depend on explanations. Common random numbers across strategies and probability levels. "
       "Intervals quantify Monte Carlo sampling uncertainty only, not human or population effects. Capacity exclusion is conditional on the script and assessment cap; feasible is not a reachability proof.")

def design(p):
    require(p['schema_version']==1,'Unsupported plan')
    require(1<=p['max_topics']<=200 and 1<=p['replicates']<=100000,'Study size outside guard')
    require(1<=p['probability_denominator']<=1000,'Invalid probability grid')
    for c,u,d,s in product(range(1,p['max_topics']+1),('positive','negative_then_positive'),PROFILES,STRATEGIES):
        yield 'topic_scale',Config(c,2,u,s,d)
    th=range(p['threshold_start_percent'],p['threshold_end_percent']+1,p['threshold_step_percent'])
    wp=range(p['positive_weight_start_percent'],p['positive_weight_end_percent']+1,p['positive_weight_step_percent'])
    for t,w,s in product(th,wp,STRATEGIES):
        yield 'parameter_grid',Config(3,2,'negative_then_positive',s,'pen_nep',threshold=Fraction(t,100),weight_positive=Fraction(w,100))
    for j in range(p['probability_denominator']+1):
        for seed in range(p['replicates']):
            for s in STRATEGIES:
                yield 'stochastic',Config(p['stochastic_topics'],p['stochastic_bank'],'stochastic',s,'pen_nep',probability=Fraction(j,p['probability_denominator']),seed=seed)

def run(p,out,pilot=None,skip_reference=False):
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'plan.json',p)
    if not skip_reference:
        print('Checking scoped quotient against original exhaustive engine...',flush=True)
        reference=verify(pilot)
        write_json(out/'reference_equivalence.json',reference)
        print(f"PASS: {reference['fresh_reference_count']} fresh full audits and {reference['previous_pilot_records_compared']} previous pilot traces",flush=True)
    else:
        write_json(out/'reference_equivalence.json',{'skipped':True})
    sources=('eum.py','dialogue.py','engine.py','logic.py','criteria.py','scenario.py','scenario_spec.py','eum_structure.py','dialogue_evaluation.py','scaled_dialogue.py','scaled_dialogue_reference.py','scaled_dialogue_experiments.py','scaled_dialogue_plots.py')
    hashes={n:sha256(source_path(n).read_bytes()).hexdigest() for n in sources}
    counts={}; statuses={}; digest=sha256(); start=perf_counter(); total=0
    with (out/'trials.csv').open('w',encoding='utf-8',newline='') as f:
        writer=None
        for family,cfg in design(p):
            time0=perf_counter();result=simulate(cfg);elapsed=perf_counter()-time0
            row={'family':family,**cfg.as_dict(),**result}
            row['outcome_class']='success' if result['success'] else 'capacity_excluded' if not result['capacity_feasible'] else 'budget_exhausted' if result['status']=='budget_exhausted' else 'feasible_not_witnessed'
            digest.update((json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode())
            row['seconds']=elapsed
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);total+=1;counts[family]=counts.get(family,0)+1
            statuses[result['status']]=statuses.get(result['status'],0)+1
            if total%10000==0:print(f'{total:,} dialogues; {perf_counter()-start:.1f} s',flush=True)
    summary={'trials':total,'families':counts,'statuses':statuses,'protocol_checks_passed':total,'seconds':perf_counter()-start,'scope':SCOPE}
    write_json(out/'summary.json',summary)
    write_json(out/'manifest.json',{'complete':True,'python':sys.version,'platform':platform.platform(),'source_sha256':hashes,'deterministic_rows_sha256':digest.hexdigest(),'trials_csv_sha256':sha256((out/'trials.csv').read_bytes()).hexdigest(),'scope':SCOPE})
    print(json.dumps(summary,indent=2),flush=True);return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=PLAN)
    parser.add_argument('--replicates',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'scaled_dialogues')
    parser.add_argument('--reference-pilot',type=Path)
    parser.add_argument('--skip-reference',action='store_true',help='Only for technical reruns after separate reference validation')
    parser.add_argument('--plot-existing',type=Path)
    parser.add_argument('--no-plots',action='store_true')
    a=parser.parse_args()
    if a.plot_existing:out=a.plot_existing
    else:
        p=json.loads(a.plan.read_text(encoding='utf-8'))
        if a.replicates is not None:p['replicates']=a.replicates
        out=run(p,a.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'),a.reference_pilot,a.skip_reference)
    if not a.no_plots:
        from experiments.scalability.scaled_dialogue_plots import plot
        plot(out)
    print('Results:',out)
