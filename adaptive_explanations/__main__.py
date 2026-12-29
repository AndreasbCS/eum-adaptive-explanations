"""Runnable demonstration and experimental entry points."""
import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Adaptive explanation dialogues: controlled research prototype')
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('demo'); d.add_argument('--condition',default='full',choices=['fixed','eum','quality','full','manuscript']); d.add_argument('--profile',default='positive',choices=['positive','counterfactual_request','first_negative','negative']); d.add_argument('--budget',type=int,default=24);d.add_argument('--xai-backend',choices=['exact','shap'],default='exact');d.add_argument('--qbaf-backend',choices=['reference','qbaf-py'],default='reference');d.add_argument('--trace',default='results/demo_trace.json')
    c=sub.add_parser('chat');c.add_argument('--condition',default='full');c.add_argument('--trace',default='results/interactive_trace.json')
    w=sub.add_parser('web');w.add_argument('--port',type=int,default=8765)
    r=sub.add_parser('replay');r.add_argument('trace')
    v=sub.add_parser('verify');v.add_argument('--budget',type=int,default=6)
    e=sub.add_parser('experiment');e.add_argument('--output',default='results');e.add_argument('--budget',type=int,default=6)
    from adaptive_explanations.core.eum import OBSERVATION_MODELS,NORMATIVE_PROFILE
    for cmd in (d,c,v):
        cmd.add_argument('--observation-model',choices=OBSERVATION_MODELS,default=NORMATIVE_PROFILE)
    a=p.parse_args()
    if a.command=='replay':
        from adaptive_explanations.replay.trace import replay_controlled_trace
        with open(a.trace,encoding='utf-8') as f: record=json.load(f)
        replay_controlled_trace(record);print('Controlled trace reproduced exactly.');return
    if a.command=='verify':
        from adaptive_explanations.core.modelcheck import bounded_check
        print(json.dumps(bounded_check(a.budget,a.observation_model),indent=2)); return
    if a.command=='experiment':
        from experiments.legacy.experiments import run
        print(json.dumps(run(a.output,a.budget),indent=2));return
    if a.command=='web':
        import uvicorn
        from adaptive_explanations.web.api import create_app
        uvicorn.run(create_app(),host='127.0.0.1',port=a.port);return
    from adaptive_explanations.scenarios.factory import scripted,make_scenario,advance_until_user,user_options
    from adaptive_explanations.core.engine import Status,audit_trace
    from adaptive_explanations.replay.trace import write_trace
    def describe(m,data):
        topic=data.topic_labels.get(m.topic,m.topic)
        return m.utterance or (f'{m.kind.value} {topic}' if m.topic else f'compute {m.operation}')
    if a.command=='demo':
        engine,data=scripted(a.condition,a.profile,a.budget,a.xai_backend,a.qbaf_backend,observation_model=a.observation_model)
        for t,m in enumerate(engine.state.D,1): print(f'{t:2} {m.agent.value} | {describe(m,data)}')
    else:
        engine,data,_=make_scenario(a.condition,observation_model=a.observation_model); displayed=0
        while engine.outcome.status==Status.RUNNING:
            for m in engine.state.D[displayed:]: print(f'{m.agent.value} | {describe(m,data)}')
            displayed=len(engine.state.D); options=user_options(engine,data)
            for i,m in enumerate(options): print(f'{i+1}. {describe(m,data)}')
            try: input_text=input('Choose a move or q to stop: ').strip()
            except (EOFError,KeyboardInterrupt): engine.abort(); break
            if input_text.lower()=='q': engine.abort(); break
            try:
                index=int(input_text)-1
                if not 0<=index<len(options): raise ValueError()
            except ValueError: print('Choose a displayed number.'); continue
            engine.advance_user(options[index]);advance_until_user(engine)
        for m in engine.state.D[displayed:]: print(f'{m.agent.value} | {describe(m,data)}')
    assert audit_trace(engine)
    Path(a.trace).parent.mkdir(parents=True,exist_ok=True);write_trace(a.trace,engine,data)
    print(f'Outcome: {engine.outcome.status.value}; trace: {a.trace}')

if __name__=='__main__': main()
