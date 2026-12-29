"""Controlled factorial experiment for observation relations.
Same recovery policy, task, priors, thresholds and deterministic user policy in
every treatment. This evaluates algorithmic behavior, not human learning.
"""
import argparse
import csv
import json
from pathlib import Path
from adaptive_explanations.core.eum import OBSERVATION_MODELS
from adaptive_explanations.core.dialogue import Kind, Agent
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.scenarios.factory import (make_scenario, configure_chat, advance_chat_until_user,
                       chat_user_options, chat_remedies)
from adaptive_explanations.replay.trace import export

# Counterfactual always receives a positive response; attribution has these patterns.
# Beyond the listed finite pattern, provide a positive response. The order of questions can
# be adaptive; user policy is defined on counts, not a matched mental-state model.
PROFILES = {
    'positive': (),
    'negative_then_positive': ('negative','positive','positive'),
    'alternating': ('negative','positive','negative','positive'),
    'persistent_negative': ('negative',)*4,
}
TOPIC_ORDER = ('counterfactual','attribution')


def trial(mode,profile,budget=24,backend='exact',qbaf_backend='reference'):
    if profile not in PROFILES: raise ValueError('Unknown profile')
    e,data,_=make_scenario(budget=budget,backend=backend,qbaf_backend=qbaf_backend,
                           observation_model=mode)
    configure_chat(e,data)
    patterns=PROFILES[profile]
    counts={c:0 for c in TOPIC_ORDER}
    answers=[]
    while e.outcome.status==Status.RUNNING:
        options=chat_user_options(e,data)
        D=e.state.D
        if D and D[-1].kind==Kind.CHECK:
            c=D[-1].topic
            n=counts[c];counts[c]+=1
            grade=patterns[n] if c=='attribution' and n<len(patterns) else 'positive'
            candidates=[m for m in options if m.kind==Kind.ANSWER and m.topic==c]
            if len(candidates)!=3: raise RuntimeError('Unexpected assessment options')
            chosen=candidates[int(grade=='negative')]
            e.advance_user(chosen)
            s=e.state
            answers.append({'t':len(s.D),'topic':c,'question':D[-1].utterance,'grade':grade,
                            'understanding':str(e.semantics(s.M.q)[s.M.und[c]])})
        else:
            visited={m.topic for m in D if m.kind==Kind.OPEN}
            chosen=None
            for c in TOPIC_ORDER:
                if c not in visited:
                    chosen=next((m for m in options if m.kind==Kind.OPEN and m.topic==c),None)
                    if chosen: break
            if chosen is None:
                chosen=next((m for m in options if m.kind==Kind.CLOSE),None)
            if chosen is None:
                e.abort();break
            e.advance_user(chosen)
        advance_chat_until_user(e)
    audit_trace(e)
    D=e.state.D
    strengths=e.semantics(e.state.M.q)
    checks=[(m.topic,m.utterance) for m in D if m.kind==Kind.CHECK]
    remedy_texts=set(chat_remedies(data).values())
    row={'observation_model':mode,'profile':profile,'outcome':e.outcome.status.value,
         'formal_moves':len(D),'checks':len(checks),'reassessments':len(checks)-len(set(checks)),
         'corrective_presentations':sum(m.agent==Agent.XA and m.kind==Kind.PRESENT and m.utterance in remedy_texts for m in D),
         **{f'U_{c}':float(strengths[e.state.M.und[c]]) for c in TOPIC_ORDER},
         'faithfulness':e.strategy.faithfulness(e.gamma),'trace_audit':True,
         'profile_valid':e.global_eum.conforms_to_profile(),
         'normative_global_eum':e.global_eum.is_eum()}
    record=export(e,data)
    record['scripted_profile']=profile
    record['assessment_history']=answers
    return row,record


def run(output='results/temporal',budget=24,backend='exact',qbaf_backend='reference'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in OBSERVATION_MODELS:
        for profile in PROFILES:
            row,record=trial(mode,profile,budget,backend,qbaf_backend)
            rows.append(row)
            path=output/f'{mode}_{profile}.json'
            path.write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    with (output/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={'scope':'synthetic fixed model, controlled users, same corrective strategy; not a human learning study',
             'budget':budget,'xai_backend':backend,'qbaf_backend':qbaf_backend,
             'runs':len(rows),'successes':sum(r['outcome']=='success' for r in rows),
             'rows':rows}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/temporal')
    parser.add_argument('--budget',type=int,default=24)
    parser.add_argument('--xai-backend',choices=['exact','shap'],default='exact')
    parser.add_argument('--qbaf-backend',choices=['reference','qbaf-py'],default='reference')
    args=parser.parse_args()
    print(json.dumps(run(args.output,args.budget,args.xai_backend,args.qbaf_backend),indent=2))


if __name__=='__main__': main()
