"""Controlled dialogue-level factorial study, using the unchanged formal engine.

Generated finite tasks contain distinct synthetic claims and shared frozen evidence.
The comparator is a fixed assessment schedule, not a purported human baseline.
"""
from __future__ import annotations

from adaptive_explanations.compatibility.sources import pinned
from adaptive_explanations.compatibility.sources import source_path
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.scenarios.factory import build_scenario, configure_chat, CHAT_FOLLOWUP, CHAT_REVIEW, chat_needs_user, chat_remedies
from adaptive_explanations.scenarios.specification import ScenarioSpec, TopicSpec, Assessment
from experiments.common.experiment_runner import response_grade
from experiments.common.experiment_metrics import collect_metrics
from experiments.common.experiment_design import digest
from adaptive_explanations.language.grounding import move_json
from experiments.diagnostics.eum_structure import ROOT, require, write_csv, write_json, topic_names

DEFAULT_PLAN=ROOT/'configs/experiments/dialogue_evaluation.json'
STRATEGIES=('adaptive','fixed_once','fixed_twice')
PROFILES=('minimal','pen_nep')
USER_PROFILES=('positive','negative_then_positive','persistent_negative','alternating','uncertain_then_positive','mixed')
VERSION='generated_dialogue_evaluation_v1'
SCOPE=("Deterministic generated synthetic tasks using the actual finite dialogue protocol, EUM and exact DF-QuAD. "
       "Shared frozen evidence, distinct topic propositions; no XAI or LLM latency, no human learning claims. "
       "User response depends only on topic and check index, not on explanation quality. The fixed schedules "
       "share the goal, vocabulary, observations and base full preference, but remove targeted correction, "
       "select assessments in a predeclared order and do not stop checking at an attained threshold. "
       "The two-pass comparator shares the nominal two-use-per-item allowance; the adaptive retry cap is a preference, not a protocol restriction. "
       "Budget curves are success-by-prefix under the recorded generous horizon, not global reachability proofs. "
       "Cell proportions describe enumerated synthetic settings, not sampling estimates of people.")

@dataclass(frozen=True)
class Trial:
    topics:int
    bank:int
    user_profile:str
    strategy:str
    dependency_profile:str
    threshold:str
    budget:int
    @property
    def id(self): return digest(asdict(self))[:24]
    def __post_init__(self):
        require(type(self.topics) is int and 1<=self.topics<=4,'Topics must be 1..4 (exhaustive move search guard)')
        require(type(self.bank) is int and 1<=self.bank<=4,'Assessment items must be 1..4')
        require(self.user_profile in USER_PROFILES and self.strategy in STRATEGIES and self.dependency_profile in PROFILES,'Invalid treatment')
        require(0<Fraction(self.threshold)<=1 and type(self.budget) is int and 1<=self.budget<=64,'Invalid threshold or budget; cap 64')


def make_spec(t):
    """One shared frozen operation; distinct topic-specific atomic propositions."""
    names=topic_names(t.topics); topics=[]; claims={}; texts={'request':'Please explain this topic.','uncertain':'I am unsure.'}
    evidence=[]
    for i,c in enumerate(names,1):
        atom=Literal(f'fixture:signal_{i}=high'); evidence.append(atom); target=frozenset({atom})
        presentation=f'The recorded signal {i} is high.'; demonstration=f'I understand that the recorded signal {i} is high.'
        claims[presentation]=target; texts[f'{c}_present']=presentation; texts[f'{c}_demo']=demonstration
        # Assessments are distinct confirmation prompts about the same proposition.
        # They are not independent measurements of comprehension.
        prompts=(f'Is it clear that signal {i} is high?',f'Can you confirm the recorded state of signal {i} is high?',
                 f'Does the explanation make the high reading of signal {i} clear?',f'Is the status of signal {i} understood as high?')
        assessments=tuple(Assessment(q,'Yes.','No.',f'For check {j} on signal {i}: its recorded state is high, rather than low.') for j,q in enumerate(prompts[:t.bank],1))
        texts.update({f'{c}_q':assessments[0].question,f'{c}_p':'Yes.',f'{c}_n':'No.'})
        topics.append(TopicSpec(c,f'Signal {i}',('read_fixture',),target,demonstration,assessments))
    return ScenarioSpec('generated_dialogue_fixture',1,tuple(topics),{'read_fixture':frozenset(evidence)},texts,claims,
                        {'fixture':True,'topics':t.topics,'bank':t.bank,'operation':'frozen synthetic evidence'},
                        threshold=Fraction(t.threshold),max_attempts=2,unique_demonstrations=True)


def fixed_strategy(engine,spec,base_criterion,passes):
    """Use exactly the same formal move space and goal; fixed assessment allocation.

    This is an experimental alternative strategy, not an amendment to the paper.
    No observation-dependent retries/remedial PRESENT priority. Closure still
    requires the shared goal eligibility and per-topic threshold for voluntary close.
    """
    engine.criterion=engine.strategy.criterion=base_criterion
    ctx=[None,None]
    remedies=set(chat_remedies(spec).values())
    def context(s):
        if ctx[0] is s:return ctx[1]
        D=s.D; _,opened,_=engine.protocol.inspect(D)
        strengths=engine.semantics(s.M.q)
        understood={c for c in opened if strengths[s.M.und[c]]>=spec.threshold}
        covered={m.topic for m in D if m.kind==Kind.PRESENT and engine.claims((m,))==spec.topic(m.topic).target_claims}
        asked=Counter((m.topic,m.utterance) for m in D if m.kind==Kind.CHECK)
        # Round-robin passes through the declared bank (no response dependence).
        next_check={}
        for c in opened:
            bank=spec.topic(c).assessments
            next_check[c]=next((a.question for j in range(passes) for a in bank if asked[c,a.question]<=j),None)
        ctx[:]=[s,(opened,understood,covered,next_check)]
        return ctx[1]
    def tie(s,m):
        opened,understood,covered,next_check=context(s)
        pending=engine.protocol.pending_request(s.D)
        complete=(m.kind==Kind.PRESENT and m.utterance not in remedies and engine.claims((m,))==spec.topic(m.topic).target_claims)
        if complete and m.topic==pending:rank=0
        elif m.kind==Kind.COMPUTE and any(c in opened and m.operation in spec.topic(c).operations and not spec.results[m.operation]<=s.K for c in opened):rank=1
        elif m.kind==Kind.CHECK and m.topic in opened&covered and m.utterance==next_check[m.topic]:rank=2
        elif m.kind==Kind.CLOSE and m.topic in understood&covered and next_check[m.topic] is None:rank=3
        elif complete and m.topic in opened-covered:rank=4
        elif m.kind==Kind.CLARIFY and m.topic in opened and m.utterance==(CHAT_REVIEW if opened-understood else CHAT_FOLLOWUP):rank=5
        else:rank=100
        return (rank,m.key())
    engine.strategy.tie_break=tie


def build_trial(t):
    spec=make_spec(t)
    engine,_,_=build_scenario(spec,condition='full',budget=t.budget,observation_model=t.dependency_profile)
    base_criterion=engine.criterion
    configure_chat(engine,spec)
    if t.strategy!='adaptive':fixed_strategy(engine,spec,base_criterion,1 if t.strategy=='fixed_once' else 2)
    return engine,spec


def grade(t,topic,index):
    profile=t.user_profile
    if profile=='mixed':profile='negative_then_positive' if int(topic[1:])%2 else 'positive'
    return response_grade(profile,index)


def user_move(engine,spec,t):
    D=engine.state.D
    if D and D[-1].kind==Kind.CHECK:
        q=D[-1]; item=next(a for a in spec.topic(q.topic).assessments if a.question==q.utterance)
        n=sum(m.kind==Kind.ANSWER and m.topic==q.topic and i and D[i-1].kind==Kind.CHECK for i,m in enumerate(D))
        g=grade(t,q.topic,n)
        move=Move(Agent.UA,Kind.ANSWER,q.topic,item.positive if g=='positive' else item.negative if g=='negative' else spec.texts['uncertain'])
    else:
        visited={m.topic for m in D if m.kind==Kind.OPEN}
        c=next((c for c in spec.topic_ids if c not in visited),None)
        if c is None:return None
        move=Move(Agent.UA,Kind.OPEN,c)
    require(engine.protocol.is_valid_prefix(D+(move,)), 'Scripted user move violates protocol')
    return move


def wants_user(engine,spec):
    # Front-load topics after their required immediate presentations. The same
    # schedule is used for all treatments; no response to an OPEN is interrupted.
    D=engine.state.D
    return chat_needs_user(engine) or bool(D and D[-1].kind==Kind.PRESENT and len({m.topic for m in D if m.kind==Kind.OPEN})<len(spec.topic_ids))


def execute(t,full_audit=True):
    start=perf_counter(); e,spec=build_trial(t); setup=perf_counter()-start
    timings=[]; start=perf_counter()
    while e.outcome.status==Status.RUNNING:
        before=perf_counter(); user=wants_user(e,spec)
        if user:
            move=user_move(e,spec,t)
            if move is None:e.abort()
            else:e.advance_user(move)
        else:move=e.advance_explainer()
        timings.append({'t':len(e.state.D),'agent':'ua' if user else 'xa','move':move.kind.value if move else e.outcome.status.value,'seconds':perf_counter()-before})
    execution=perf_counter()-start
    if full_audit:require(audit_trace(e),'Formal audit failed')
    metrics=collect_metrics(e,spec)
    for c in spec.topic_ids:
        aa=[a for a in metrics['assessment_history'] if a['topic']==c]
        require(all(a['observation']==grade(t,c,i) for i,a in enumerate(aa)),'Scripted observation mismatch')
    moves=[move_json(m) for m in e.gamma.D]
    # Record every formal state compactly; deterministic scores, observations,
    # moves and evidence, without repeating the large global EUM in every trace.
    states=[]
    for i,s in enumerate(e.gamma.states):
        v=e.semantics(s.M.q)
        states.append({'t':i,'strengths':{k:str(x) for k,x in sorted(v.items())},'active':sorted(s.M.q.arguments),
                       'evidence':sorted(map(str,s.K)), 'observations':[] if i==0 else [dict(kind=o.kind.value,topic=o.topic,time=o.time) for o in sorted(e.gamma.observations[i-1])]})
    record={'version':VERSION,'trial':asdict(t),'trial_id':t.id,'moves':moves,'states':states,'metrics':metrics}
    return record,{'setup_seconds':setup,'dialogue_seconds':execution,'steps':timings}


def normalize_plan(raw):
    keys={'schema_version','budget','topics','bank_sizes','strategies','dependency_profiles','user_profiles','threshold','stress_profiles','threshold_levels'}
    require(isinstance(raw,dict) and set(raw)==keys and raw['schema_version']==1,'Invalid dialogue evaluation plan')
    p=dict(raw); require(type(p['budget']) is int and 1<=p['budget']<=64,'Budget must be 1..64')
    for key in ('topics','bank_sizes'):
        require(isinstance(p[key],list) and p[key] and all(type(x) is int and 1<=x<=4 for x in p[key]),f'Invalid {key}')
        p[key]=sorted(set(p[key]))
    for key,allowed in (('strategies',STRATEGIES),('dependency_profiles',PROFILES),('user_profiles',USER_PROFILES),('stress_profiles',USER_PROFILES)):
        require(isinstance(p[key],list) and (p[key] or key=='stress_profiles') and set(p[key])<=set(allowed),f'Invalid {key}')
        p[key]=[x for x in allowed if x in p[key]]
    require(isinstance(p['threshold_levels'],list) and p['threshold_levels'],'Invalid threshold levels')
    p['threshold']=str(Fraction(p['threshold']));p['threshold_levels']=[str(x) for x in sorted({Fraction(v) for v in p['threshold_levels']}|{Fraction(p['threshold'])})]
    require(all(0<Fraction(x)<=1 for x in p['threshold_levels']),'Threshold outside (0,1]')
    return p


def design(raw):
    p=normalize_plan(raw); trials={}
    def add(family,c,b,u,s,d,theta):
        t=Trial(c,b,u,s,d,theta,p['budget']); trials.setdefault(t.id,[t,[]]);trials[t.id][1].append(family)
    for c,b,u,s,d in product(p['topics'],p['bank_sizes'],p['user_profiles'],p['strategies'],p['dependency_profiles']):
        add('core',c,b,u,s,d,p['threshold'])
    # Stress scripts hold task size, bank, threshold and normative profile fixed.
    b=2 if 2 in p['bank_sizes'] else p['bank_sizes'][-1]; normative='pen_nep' if 'pen_nep' in p['dependency_profiles'] else p['dependency_profiles'][-1]
    for u,s in product(p['stress_profiles'],p['strategies']):add('stress',p['topics'][-1],b,u,s,normative,p['threshold'])
    # Threshold sensitivity reuses core points where possible; recovery case.
    c=2 if 2 in p['topics'] else p['topics'][0]; u='negative_then_positive' if 'negative_then_positive' in p['user_profiles'] else p['user_profiles'][0]
    for theta,s in product(p['threshold_levels'],p['strategies']):add('threshold',c,b,u,s,normative,theta)
    require(len(trials)<=200,'Study guard: at most 200 distinct trials')
    return [(t,tuple(families)) for t,families in trials.values()]


def capacity_bound(t):
    """Relaxed per-topic scripted-response bound, conditional on item-use cap.

    No DK because the specified user policy never ASSERTs. Request observations
    do not change U. The actual dialogue budget, distinct questions and protocol
    are ignored in this bound; it is not sufficient for dialogue success.
    """
    from adaptive_explanations.core.eum import Observation
    from experiments.diagnostics.eum_structure import independent_strengths
    cap=t.bank*(1 if t.strategy=='fixed_once' else 2); result={}
    for c in topic_names(t.topics):
        events=[]; scores=[]
        for i in range(cap+1):
            if i:
                g=grade(t,c,i-1)
                if g!='unclassified':events.append(Observation(ObservationType(g),c,i))
            scores.append(independent_strengths((c,),tuple(events),{'K':'2/5','U':'1/5','N':'1/2'},
                          {'request':'4/5','positive':'3/5','negative':'3/5','demonstrate':'3/5'},t.dependency_profile)[f'U:{c}'])
        first=next((i for i,v in enumerate(scores) if v>=Fraction(t.threshold)),None)
        result[c]={'min_responses':first,'max_U':str(max(scores)),'cap':cap}
    possible=all(x['min_responses'] is not None for x in result.values())
    # Each successful topic requires one OPEN, PRESENT and CLOSE, and each
    # assessment response requires CHECK + ANSWER; one shared COMPUTE minimum.
    lower=1+3*t.topics+2*sum(x['min_responses'] for x in result.values()) if possible else None
    return result,lower


def derive(t,families,r,timing):
    m=r['metrics']; bounds,lower=capacity_bound(t)
    counts=Counter(x['kind'] for x in r['moves']); item_counts=Counter((x['topic'],x['utterance']) for x in r['moves'] if x['kind']=='check')
    cap=1 if t.strategy=='fixed_once' else 2
    respected=all(n<=cap for n in item_counts.values())
    if respected and m['success']:require(lower is not None and m['moves']>=lower,'Success contradicts conditional response/move bound')
    if t.strategy!='adaptive':require(respected,'Fixed schedule exceeded per-item allocation')
    status_class=('success' if m['success'] else 'capacity_bound_excluded' if respected and lower is None else 'budget_exhausted' if m['status']=='budget_exhausted' else 'feasible_not_witnessed')
    scores=[Fraction(x['final_understanding']) for x in m['topics']]
    out={'trial_id':t.id,**asdict(t),'families':'|'.join(families),'status':m['status'],'outcome_class':status_class,'success':m['success'],
         'moves':m['moves'],'checks':m['check_moves'],'presentations':m['presentation_moves'],'remedies':m['remedial_presentations'],'repeat_checks':m['repeat_checks'],
         'compute':counts['compute'],'open_close':counts['open']+counts['close'],'clarify':counts['clarify'],'answers':counts['answer'],
         'positive':m['positive_observations'],'negative':m['negative_observations'],'unclassified':m['unclassified_answers'],
         'covered_topics':len({z['topic'] for z in r['moves'] if z['kind']=='present'}), 'goals_reached':sum(v>=Fraction(t.threshold) for v in scores),
         'min_U':str(min(scores)),'mean_U':str(sum(scores)/len(scores)),'min_relaxed_ceiling':str(min(Fraction(x['max_U']) for x in bounds.values())),
         'conditional_capacity_feasible':lower is not None,'cap_respected':respected,'move_lower_bound':lower,'success_excess_moves':m['moves']-lower if m['success'] and lower is not None else None,
         'negative_topics':sum(x['negative_observed'] for x in m['topics']),'recovered_topics':sum(x['first_recovery_crossing_time'] is not None for x in m['topics']),
         'formal_audit_passed':True,'setup_seconds':timing['setup_seconds'],'dialogue_seconds':timing['dialogue_seconds']}
    topics=[{'trial_id':t.id,**x,**bounds[x['topic']]} for x in m['topics']]
    strength=[]
    for s in r['states']:
        for c in topic_names(t.topics):strength.append({'trial_id':t.id,'move':s['t'],'topic':c,'K':s['strengths'][f'K:{c}'],'U':s['strengths'][f'U:{c}'],'N':s['strengths'][f'N:{c}']})
    return out,topics,strength


def source_hashes():
    names=('dialogue_evaluation.py','dialogue_evaluation_plots.py','eum.py','dialogue.py','engine.py','logic.py','criteria.py','scenario.py','scenario_spec.py','experiment_metrics.py','experiment_runner.py','eum_structure.py')
    return {n:sha256(source_path(n).read_text(encoding='utf-8').encode()).hexdigest() for n in names}


def budget_validation(results,records):
    # A finite matched boundary check: one small successful recovery case and
    # one small fixed case, reexecute on the shortened actual global horizons.
    validations=[]
    for strategy in ('adaptive','fixed_twice'):
        match=next((r for r in results if r['success'] and r['topics']==1 and r['strategy']==strategy and r['user_profile']=='negative_then_positive' and r['dependency_profile']=='pen_nep'),None)
        if match is None:continue
        original=records[match['trial_id']];n=match['moves']
        for b in (n-1,n):
            t=Trial(**{**original['trial'],'budget':b});fresh,_=execute(t)
            require(fresh['moves']==original['moves'][:b] and fresh['states']==original['states'][:b+1],'Shortened horizon changed the matched trajectory prefix')
            require(fresh['metrics']['success']==(b==n),'Budget boundary validation failed')
            validations.append({'trial_id':match['trial_id'],'budget':b,'status':fresh['metrics']['status'],'prefix_match':True})
    return validations


def verify(folder):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    require(manifest['sources']==source_hashes() or pinned('dialogue', manifest['sources'], source_hashes()),'Study/core source fingerprint mismatch')
    for name,value in manifest['artifacts_sha256'].items():require(sha256((folder/name).read_bytes()).hexdigest()==value,f'Checksum mismatch: {name}')
    cases=design(manifest['plan'])
    with (folder/'records.jsonl').open(encoding='utf-8') as f:
        for i,(t,families) in enumerate(cases,1):
            saved=json.loads(f.readline());fresh,_=execute(t)
            require(saved==fresh,f'Replay mismatch {t.id}')
            if i%10==0 or i==len(cases):print(f'Replay {i}/{len(cases)}',flush=True)
        require(not f.read().strip(),'Unexpected extra record')
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,default=DEFAULT_PLAN);parser.add_argument('--output',type=Path,default=ROOT/'results/dialogue_evaluation');parser.add_argument('--verify',type=Path);parser.add_argument('--no-plots',action='store_true');args=parser.parse_args(argv)
    if args.verify:
        verify(args.verify);print('PASS: exact dialogue reconstruction and artifact checksums');return
    require(__debug__,'Formal audit requires assertions enabled')
    p=normalize_plan(json.loads(args.plan.read_text(encoding='utf-8')));cases=design(p)
    out=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    results=[];topics=[];strength=[];moves=[];timesteps=[];records={}
    start=perf_counter()
    with (out/'records.jsonl').open('w',encoding='utf-8') as f:
        for i,(t,families) in enumerate(cases,1):
            r,timing=execute(t);records[t.id]=r;f.write(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n');f.flush()
            row,ts,ss=derive(t,families,r,timing);results.append(row);topics.extend(ts);strength.extend(ss)
            moves.extend({'trial_id':t.id,'t':j,**m,'evidence':json.dumps(m['evidence'])} for j,m in enumerate(r['moves'],1))
            timesteps.extend({'trial_id':t.id,**v} for v in timing['steps'])
            if i%5==0 or i==len(cases):print(f'[{i}/{len(cases)}] c={t.topics}, bank={t.bank}, {t.user_profile}, {t.strategy}, {t.dependency_profile}: {row["status"]}, {row["moves"]} moves',flush=True)
    # Numeric outputs are all derived from audited dialogue trajectories.
    for name,rows in (('trials',results),('topics',topics),('strengths',strength),('moves',moves),('move_timings',timesteps)):write_csv(out/(name+'.csv'),rows)
    validation=budget_validation(results,records);write_json(out/'budget_validation.json',validation)
    summary={'trials':len(results),'core_trials':sum('core' in v['families'].split('|') for v in results),'successes':sum(v['success'] for v in results),'outcome_classes':dict(Counter(v['outcome_class'] for v in results)),
             'formal_audits_passed':len(results),'boundary_reexecutions':len(validation),'cap_respected':sum(v['cap_respected'] for v in results),'elapsed_seconds':perf_counter()-start,'scope':SCOPE}
    if not args.no_plots:
        from experiments.diagnostics.dialogue_evaluation_plots import plot_all
        summary['figures']=plot_all(out,p,results,topics,strength,timesteps)
    else:summary['figures']=0
    write_json(out/'summary.json',summary)
    write_json(out/'manifest.json',{'version':VERSION,'plan':p,'sources':source_hashes(),'python':platform.python_version(),'platform':platform.platform(),'scope':SCOPE,
                                   'artifacts_sha256':{f.relative_to(out).as_posix():sha256(f.read_bytes()).hexdigest() for f in out.rglob('*') if f.is_file()}})
    print(json.dumps(summary,indent=2));print('Results:',out)


if __name__=='__main__':main()
