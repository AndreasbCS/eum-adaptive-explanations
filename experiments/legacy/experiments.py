"""Reproducible computational pilot; no human outcome claims."""
import csv,json,time,platform,sys
from pathlib import Path
from statistics import median
from adaptive_explanations.core.modelcheck import bounded_check
from adaptive_explanations.scenarios.factory import scripted
from adaptive_explanations.replay.trace import write_trace
from adaptive_explanations.core.dialogue import Kind
from adaptive_explanations.core.eum import full_minimal_eum,dfquad


def run(output='results',modelcheck_budget=6):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    checks=bounded_check(modelcheck_budget,observation_model="minimal")
    (out/'bounded_model_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    rows=[]
    for condition in ('fixed','eum','quality','full','manuscript'):
        for profile in ('positive','counterfactual_request','first_negative','negative'):
            start=time.perf_counter(); e,data=scripted(condition,profile,budget=18,observation_model="minimal"); seconds=time.perf_counter()-start
            first=next((m.topic for m in e.state.D if m.kind==Kind.PRESENT),'')
            rows.append({'observation_model':'minimal','condition':condition,'scripted_profile':profile,'status':e.outcome.status.value,'formal_goal':e.outcome.goal,'formal_faithfulness':e.strategy.faithfulness(e.gamma),'moves':len(e.state.D),'compute_moves':sum(m.kind==Kind.COMPUTE for m in e.state.D),'first_present_topic':first,'present_word_count':sum(len(m.utterance.split()) for m in e.state.D if m.kind==Kind.PRESENT),'wall_seconds_including_audit':round(seconds,6)})
            write_trace(out/f'trace_{condition}_{profile}.json',e,data)
    with (out/'scripted_dialogues.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Separate evaluation of exact DF-QuAD on induced small DAGs; timings descriptive only.
    timings=[]
    for topics in (1,5,10,20):
        for times in (1,5,10):
            M=full_minimal_eum({f'c{i}' for i in range(topics)},range(1,times+1),observation_model="minimal")
            loops=[]
            for _ in range(5):
                start=time.perf_counter(); values=dfquad(M.q); loops.append(time.perf_counter()-start)
            timings.append({'topics':topics,'time_points':times,'arguments':len(M.q.arguments),'edges':len(M.q.attacks|M.q.supports),'median_seconds':median(loops),'min_seconds':min(loops),'repetitions':5})
    with (out/'dfquad_scaling.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(timings[0])); w.writeheader(); w.writerows(timings)
    summary={'observation_model':'minimal','python':sys.version,'platform':platform.platform(),'bounded_check':checks,'scripted_runs':len(rows),'successes':sum(r['status']=='success' for r in rows),'faithfulness_failures':sum(not r['formal_faithfulness'] for r in rows),'note':'Synthetic scripted users, one task, exact reference DF-QuAD; not evidence of human comprehension or comparative efficacy. Wall times include independent trace audit and setup.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
