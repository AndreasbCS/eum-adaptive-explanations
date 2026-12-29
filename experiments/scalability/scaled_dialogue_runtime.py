"""Dense, warmed, repeated timings of the restricted dialogue implementation."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from time import perf_counter
from experiments.scalability.scaled_dialogue import Config, STRATEGIES, simulate
from experiments.diagnostics.eum_structure import write_csv, write_json

def benchmark(out, repetitions=7, max_topics=100):
    require=(type(repetitions) is int and 3<=repetitions<=100 and 1<=max_topics<=200)
    if not require:raise ValueError('Require 3..100 repetitions and 1..200 topics')
    out=Path(out)
    jobs=[(c,s) for c in range(1,max_topics+1) for s in STRATEGIES]
    # Warm each distinct fixture and score pattern before timing, then randomize
    # order within each technical repetition. No other workload is intended.
    configs={j:Config(j[0],2,'positive',j[1],'pen_nep') for j in jobs}
    expected={j:simulate(configs[j])['trace_sha256'] for j in jobs}
    rng=random.Random(24122026);rows=[]
    for r in range(repetitions):
        order=jobs.copy();rng.shuffle(order)
        for c,s in order:
            t=perf_counter();m=simulate(configs[c,s]);seconds=perf_counter()-t
            if m['trace_sha256']!=expected[c,s]:raise ValueError('Timing replay mismatch')
            rows.append({'topics':c,'strategy':s,'technical_repetition':r+1,'moves':m['moves'],'seconds':seconds,'trace_sha256':m['trace_sha256']})
        print(f'Runtime block {r+1}/{repetitions}',flush=True)
    write_csv(out/'runtime_repetitions.csv',rows)
    write_json(out/'runtime_manifest.json',{'repetitions':repetitions,'max_topics':max_topics,'measurements':len(rows),'platform':platform.platform(),'python':platform.python_version(),
        'csv_sha256':sha256((out/'runtime_repetitions.csv').read_bytes()).hexdigest(),
        'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Technical repeats of warmed restricted quotient, randomized order within block, no general engine baseline, no LLM or XAI. Not independent users.'})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('--repetitions',type=int,default=7);p.add_argument('--max-topics',type=int,default=100)
    a=p.parse_args();benchmark(a.results,a.repetitions,a.max_topics)
    from experiments.scalability.scaled_dialogue_plots import plot
    plot(a.results)
