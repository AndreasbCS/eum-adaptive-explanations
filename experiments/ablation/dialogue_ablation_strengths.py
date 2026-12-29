"""Threshold-independent directional response magnitudes on forced histories."""
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from experiments.scalability.scaled_dialogue import scores, ABLATION_PROFILES
from experiments.diagnostics.eum_structure import write_csv, write_json

def diagnostics(out):
    # Imports here avoid a module-interpreter/launcher dependency cycle.
    from experiments.ablation.dialogue_ablation_study import history, uniforms, masks, probability_weights, sha
    out=Path(out);p=json.loads((out/'plan.json').read_text(encoding='utf-8'));h=2*p['bank'];n=p['replicates'];f=Fraction(3,5)
    u=uniforms(n,1,h);tables={}
    for d in ABLATION_PROFILES:
        inc=np.zeros(1<<h);dec=np.zeros(1<<h)
        for mask in range(1<<h):
            seq=history(mask,h);v=[scores(d,f,f,True,seq[:j])[1] for j in range(h+1)]
            inc[mask]=max([0.]+[float(v[j+1]-v[j]) for j,g in enumerate(seq) if g=='positive' and 'negative' in seq[:j]])
            dec[mask]=max([0.]+[float(v[j]-v[j+1]) for j,g in enumerate(seq) if g=='negative' and 'positive' in seq[:j]])
        tables[d]=(inc,dec)
    rows=[]
    for j in range(p['probability_denominator']+1):
        pr=Fraction(j,p['probability_denominator']);ms=masks(u,pr)[:,0];w=probability_weights(h,pr)
        for d,(inc,dec) in tables.items():
            for event,a in [('max_positive_recovery',inc),('max_negative_loss',dec)]:
                x=a[ms];m=float(x.mean());err=1.959963984540054*float(x.std(ddof=1))/np.sqrt(n)
                rows.append({'probability':float(pr),'profile':d,'event':event,'n':n,'mean':m,'ci_low':max(0,m-err),'ci_high':min(1,m+err),'exact_mean':float(w@a)})
    write_csv(out/'strength_reversal_magnitude.csv',rows)
    write_json(out/'strength_diagnostics_manifest.json',{'scope':'Max within-history directional change in U following opposite evidence; zero if no such response or positive directional change. Forced complete local history, not actual stopped trajectory; unconditional expectation. Bands: pointwise normal-approximation 95% Monte Carlo mean intervals.','csv_sha256':sha(out/'strength_reversal_magnitude.csv'),'source_sha256':sha(Path(__file__))})
