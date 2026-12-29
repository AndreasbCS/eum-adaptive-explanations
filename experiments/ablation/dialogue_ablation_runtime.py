"""Warm randomized-block timing of actual quotient trajectories."""
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import platform
import random
from time import perf_counter
from experiments.scalability.scaled_dialogue import Config, simulate, ABLATION_PROFILES, ABLATION_STRATEGIES
from experiments.diagnostics.eum_structure import write_csv, write_json, require
from experiments.ablation.dialogue_ablation_study import sha

def benchmark(out):
    out=Path(out);p=json.loads((out/'plan.json').read_text(encoding='utf-8'));n=p['runtime_repetitions']
    # 7 unique cells per topic count; shared full-adaptive condition counted once.
    treatments=sorted({(d,'adaptive') for d in ABLATION_PROFILES}|{('pen_nep',s) for s in ABLATION_STRATEGIES})
    jobs=[(c,d,s) for c in range(1,p['scale_max_topics']+1) for d,s in treatments]
    configs={j:Config(j[0],p['bank'],'alternating',j[2],j[1],threshold='4/5') for j in jobs}
    expected={j:simulate(cfg)['trace_sha256'] for j,cfg in configs.items()}
    rng=random.Random(921487);rows=[]
    for rep in range(n):
        order=jobs.copy();rng.shuffle(order)
        for c,d,s in order:
            t=perf_counter();r=simulate(configs[c,d,s]);elapsed=perf_counter()-t
            require(r['trace_sha256']==expected[c,d,s],'Runtime trace replay mismatch')
            rows.append({'topics':c,'profile':d,'strategy':s,'repetition':rep+1,'seconds':elapsed,'moves':r['moves'],'status':r['status'],'trace_sha256':r['trace_sha256']})
        print(f'Runtime block {rep+1}/{n}',flush=True)
    write_csv(out/'runtime_repetitions.csv',rows)
    write_json(out/'runtime_manifest.json',{'measurements':len(rows),'repetitions_per_cell':n,'platform':platform.platform(),'csv_sha256':sha(out/'runtime_repetitions.csv'),
                'source_sha256':sha(Path(__file__)),'scope':'Warm randomized blocks, alternating negative/positive script, actual scoped quotient trajectory including conditional bound and protocol check. IQR of technical repeats; configurations can have different dialogue length. Not unrestricted engine timing.'})
