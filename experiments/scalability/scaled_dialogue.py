"""Exact quotient of the generated-dialogue fixture and three pilot strategies.

Not a replacement for the general exhaustive engine. Applies ONLY to the one
shared consistent operation, unique singleton topic claims, fixed confirmation
bank, front-loaded OPEN/ANSWER script and named strategy variants documented in
DIALOGUE_SCALE.md. It retains actual Move objects and checks the full unchanged
protocol, while representing the inclusion-minimal global EUM implicitly.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
from collections import Counter

from adaptive_explanations.core.dialogue import Agent, Kind, Move, Vocabulary, DialogueProtocol
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.scenarios.factory import CHAT_REVIEW, CHAT_FOLLOWUP
from adaptive_explanations.core.eum import Observation, ObservationType
from experiments.common.experiment_runner import response_grade
from experiments.diagnostics.eum_structure import independent_strengths, require
from adaptive_explanations.language.grounding import move_json

STRATEGIES=('adaptive','fixed_once','fixed_twice')
PROFILES=('minimal','pen_nep')
# Preserve the legacy study's constants; these variants are opt-in.
ABLATION_PROFILES=('minimal','pen','nep','pen_nep')
ABLATION_STRATEGIES=('fixed_twice','fixed_threshold','adaptive_no_remedy','adaptive')
SCRIPTS=('positive','negative_then_positive','persistent_negative','alternating','uncertain_then_positive','mixed','stochastic')
FIXED_PRIORS={'K':'2/5','U':'1/5','N':'1/2'}

@dataclass(frozen=True)
class Config:
    topics:int
    bank:int
    user_profile:str
    strategy:str
    dependency_profile:str
    threshold:Fraction=Fraction(4,5)
    weight_positive:Fraction=Fraction(3,5)
    weight_negative:Fraction=Fraction(3,5)
    probability:Fraction=Fraction(1,2)
    seed:int=0
    budget:int=0
    def __post_init__(self):
        require(type(self.topics) is int and 1<=self.topics<=200 and type(self.bank) is int and 1<=self.bank<=4,'Generated fixture guard: 1..200 topics, 1..4 items')
        require(self.strategy in set(STRATEGIES)|set(ABLATION_STRATEGIES) and self.dependency_profile in ABLATION_PROFILES and self.user_profile in SCRIPTS,'Unknown generated treatment')
        if self.strategy in ('fixed_threshold','adaptive_no_remedy'):
            require(self.user_profile!='uncertain_then_positive','New ablation policies are restricted to binary assessments')
        for k in ('threshold','weight_positive','weight_negative','probability'):
            v=Fraction(str(getattr(self,k)));require(0<=v<=1 and (k!='threshold' or v>0),f'Invalid {k}');object.__setattr__(self,k,v)
        require(type(self.seed) is int and 0<=self.seed<2**32,'Invalid seed')
        if self.budget==0:object.__setattr__(self,'budget',1+self.topics*(5+6*self.bank))
        require(type(self.budget) is int and 1<=self.budget<=10000,'Invalid budget')
    def as_dict(self):
        return {'topics':self.topics,'bank':self.bank,'user_profile':self.user_profile,'strategy':self.strategy,'dependency_profile':self.dependency_profile,
                'threshold':str(self.threshold),'weight_positive':str(self.weight_positive),'weight_negative':str(self.weight_negative),'probability':str(self.probability),'seed':self.seed,'budget':self.budget}

@lru_cache(maxsize=256)
def fixture(c,b):
    names=tuple(f'c{i:03d}' for i in range(1,c+1)); atoms=tuple(Literal(f'fixture:signal_{i}=high') for i in range(1,c+1)); facts=frozenset(atoms)
    # For singleton required literal p, lexicographically least supporting
    # evidence set comprises all obtained literals <= p under Move.key().
    evidence=tuple(frozenset(a for a in facts if str(a)<=str(p)) for p in atoms)
    text={'Please explain this topic.','I am unsure.','Yes.','No.',CHAT_REVIEW,CHAT_FOLLOWUP}; moves={}; questions=[]
    for i,name in enumerate(names):
        n=i+1;q=(f'Is it clear that signal {n} is high?',f'Can you confirm the recorded state of signal {n} is high?',f'Does the explanation make the high reading of signal {n} clear?',f'Is the status of signal {n} understood as high?')[:b];questions.append(q)
        ordinary=f'The recorded signal {n} is high.';demo=f'I understand that the recorded signal {n} is high.';text.update((ordinary,demo,*q))
        moves['open',i,-1]=Move(Agent.UA,Kind.OPEN,name);moves['close',i,-1]=Move(Agent.XA,Kind.CLOSE,name)
        moves['present',i,-1]=Move(Agent.XA,Kind.PRESENT,name,ordinary,evidence[i])
        for j,question in enumerate(q):
            remedy=f'For check {j+1} on signal {n}: its recorded state is high, rather than low.';text.add(remedy)
            moves['check',i,j]=Move(Agent.XA,Kind.CHECK,name,question)
            moves['present',i,j]=Move(Agent.XA,Kind.PRESENT,name,remedy,evidence[i])
        for j,utterance in enumerate(('Yes.','No.','I am unsure.')):moves['answer',i,j]=Move(Agent.UA,Kind.ANSWER,name,utterance)
        for j,utterance in enumerate((CHAT_REVIEW,CHAT_FOLLOWUP)):moves['clarify',i,j]=Move(Agent.XA,Kind.CLARIFY,name,utterance)
    moves['compute',-1,-1]=Move(Agent.XA,Kind.COMPUTE,operation='read_fixture')
    vocab=Vocabulary(frozenset(names),frozenset(text),{'read_fixture':facts},facts,{n:('read_fixture',) for n in names})
    return names,atoms,moves,tuple(questions),DialogueProtocol(vocab)

@lru_cache(maxsize=300000)
def _uniform(seed,i,j):
    # Counter-keyed paired draws, deterministic across strategy and all sweeps.
    return int.from_bytes(sha256(f'generated_user_v1:{seed}:{i}:{j}'.encode()).digest()[:8],'big')

def grade(cfg,i,j):
    if cfg.user_profile=='stochastic':return 'positive' if _uniform(cfg.seed,i,j)*cfg.probability.denominator < cfg.probability.numerator*2**64 else 'negative'
    p=cfg.user_profile
    if p=='mixed':p='negative_then_positive' if i%2==0 else 'positive'
    return response_grade(p,j)

@lru_cache(maxsize=100000)
def scores(profile,wp,wn,opened,grades):
    # Time gaps and absolute times do not change this minimal topic component;
    # relative order of actual P/N observations does. A request changes only N.
    events=[]
    if opened:events.append(Observation(ObservationType.REQUEST,'c',1))
    for j,g in enumerate(grades,2):
        if g!='unclassified':events.append(Observation(ObservationType(g),'c',j))
    v=independent_strengths(('c',),tuple(events),FIXED_PRIORS,{'request':'4/5','positive':str(wp),'negative':str(wn),'demonstrate':'3/5'},profile)
    return v['K:c'],v['U:c'],v['N:c']


def bound(cfg, response=None):
    get_grade=grade if response is None else response
    cap=cfg.bank*(1 if cfg.strategy=='fixed_once' else 2);lower=1+3*cfg.topics;ceiling=Fraction(1);possible=True
    for i in range(cfg.topics):
        seq=tuple(get_grade(cfg,i,j) for j in range(cap));vals=[scores(cfg.dependency_profile,cfg.weight_positive,cfg.weight_negative,True,seq[:j])[1] for j in range(cap+1)]
        ceiling=min(ceiling,max(vals)); first=next((j for j,u in enumerate(vals) if u>=cfg.threshold),None)
        if first is None:possible=False
        else:lower+=2*first
    return (lower if possible else None,ceiling)


def simulate(cfg,capture=False,*,response=None):
    """Produce each actual dialogue move, using a proven fixture-specific quotient.

    At every non-pending XA state the high-priority candidates are the repair,
    unclassified response presentation (if maximal), retries, close, next check,
    or designated clarification. No fallback is needed on this restricted script.
    Complete protocol validity, faithful support and terminal goal are audited.
    """
    get_grade=grade if response is None else response
    c,b=cfg.topics,cfg.bank;names,atoms,moveset,questions,protocol=fixture(c,b)
    D=[];tokens=[];observations=[]; opened=set();next_open=0;obtained=False;pending=None;covered=set();grades=[[] for _ in names];asked=[[0]*b for _ in names]
    latest_present=[-1]*c;latest_check=[-1]*c;negative_repaired=[[] for _ in names];negative_times=[None]*c;recovered=[False]*c
    initial=scores(cfg.dependency_profile,cfg.weight_positive,cfg.weight_negative,False,());vs=[initial]*c; status='running'; last_grade=None; last_item=None; hist=[]
    counts=Counter();check_count=0;remedy_count=0;positive_count=negative_count=uncertain_count=0
    def update(i):vs[i]=scores(cfg.dependency_profile,cfg.weight_positive,cfg.weight_negative,True,tuple(grades[i]))
    def check_priority(i,j):
        if j==0 and vs[i][1]<cfg.threshold:return 1 if latest_present[i]>latest_check[i] else 4
        return 10
    def choose():
        if pending is not None:return ('present',pending,-1) if obtained else ('compute',-1,-1)
        require(opened and covered==set(range(next_open)),'Quotient requires front-loaded covered topics')
        understood={i for i in opened if vs[i][1]>=cfg.threshold}
        if cfg.strategy in ('adaptive','adaptive_no_remedy'):
            if tokens and tokens[-1][0]=='answer':
                i=tokens[-1][1]
                if last_grade=='negative' and cfg.strategy=='adaptive':return 'present',i,last_item
                if last_grade=='unclassified' and vs[i][2]==max(vs[j][2] for j in opened):return 'present',i,-1
            retries=[]
            for i in opened:
                j=next((j for j in reversed(negative_repaired[i]) if asked[i][j]<2),None)
                if j is not None:retries.append((check_priority(i,j),i,j))
            if retries:
                _,i,j=min(retries);return 'check',i,j
            if understood and (len(opened)>1 or all(v[1]>=cfg.threshold for v in vs)):
                return 'close',min(understood),-1
            unused=[]
            for i in opened-understood:
                j=next((j for j,n in enumerate(asked[i]) if not n),None)
                if j is not None:unused.append((check_priority(i,j),i,j))
            if unused:
                _,i,j=min(unused);return 'check',i,j
            unfinished=opened-understood;eligible=unfinished or opened;last_i=tokens[-1][1];i=last_i if last_i in eligible else min(eligible)
            return 'clarify',i,0 if unfinished else 1
        passes=1 if cfg.strategy=='fixed_once' else 2
        if cfg.strategy=='fixed_threshold' and understood and (len(opened)>1 or all(v[1]>=cfg.threshold for v in vs)):
            return 'close',min(understood),-1
        for i in sorted(opened-understood if cfg.strategy=='fixed_threshold' else opened):
            j=next((j for r in range(passes) for j,n in enumerate(asked[i]) if n<=r),None)
            if j is not None:return 'check',i,j
        if understood and (len(opened)>1 or all(v[1]>=cfg.threshold for v in vs)):return 'close',min(understood),-1
        return 'clarify',min(opened),0 if opened-understood else 1
    def snapshot():
        # Used only for validation; exact original active argument IDs and scores.
        values={};obs=[]
        for i,name in enumerate(names):
            events=[Observation(ObservationType(k),name,t) for k,a,t in observations if a==i]
            v=independent_strengths((name,),tuple(events),FIXED_PRIORS,{'request':'4/5','positive':str(cfg.weight_positive),'negative':str(cfg.weight_negative),'demonstrate':'3/5'},cfg.dependency_profile)
            values.update(v)
        if observations and observations[-1][2]==len(D):
            k,i,t=observations[-1];obs=[dict(kind=k,topic=names[i],time=t)]
        return {'t':len(D),'strengths':{k:str(v) for k,v in sorted(values.items())},'active':sorted(values),'evidence':sorted(map(str,atoms)) if obtained else [],'observations':obs}
    if capture:hist.append(snapshot())
    while status=='running':
        # Same forced-user rule and front-loaded voluntary topic introductions.
        if not tokens or tokens[-1][0]=='clarify' or (tokens[-1][0]=='present' and next_open<c):
            if next_open==c:status='aborted';break
            token=('open',next_open,-1)
        elif tokens[-1][0]=='check':
            _,i,j=tokens[-1];last_item=j;last_grade=get_grade(cfg,i,len(grades[i]));token=('answer',i,('positive','negative','unclassified').index(last_grade))
        else:token=choose()
        kind,i,j=token;D.append(moveset[token]);tokens.append(token);t=len(D);counts[kind]+=1
        if kind=='open':
            require(i==next_open and pending is None,'Invalid opening');next_open+=1;opened.add(i);pending=i;observations.append(('request',i,t));update(i)
        elif kind=='compute':obtained=True
        elif kind=='present':
            require(obtained and i in opened and atoms[i] in D[-1].evidence,'Unfaithful presentation');covered.add(i)
            if j==-1:latest_present[i]=t
            else:remedy_count+=1;negative_repaired[i].append(j)
            if pending is not None:require(i==pending,'Wrong response');pending=None
        elif kind=='check':
            require(i in opened and pending is None,'Check outside open topic');asked[i][j]+=1;latest_check[i]=t;check_count+=1
        elif kind=='answer':
            require(len(tokens)>1 and tokens[-2][0]=='check' and tokens[-2][1]==i,'Unmatched answer');old=vs[i][1];grades[i].append(last_grade)
            if last_grade!='unclassified':observations.append((last_grade,i,t))
            if last_grade=='negative':
                negative_count+=1
                if negative_times[i] is None:negative_times[i]=t
                # The no-remedy control directly retries the negative check.
                if cfg.strategy=='adaptive_no_remedy':negative_repaired[i].append(last_item)
            elif last_grade=='positive':positive_count+=1
            else:uncertain_count+=1
            update(i)
            if negative_times[i] is not None and old<cfg.threshold<=vs[i][1]:recovered[i]=True
        elif kind=='close':
            require(i in opened and vs[i][1]>=cfg.threshold,'Invalid closure');opened.remove(i)
            if not opened:status='success' if all(v[1]>=cfg.threshold for v in vs) and len(covered)==c else 'goal_or_property_failure'
        elif kind=='clarify':
            require(i in opened and pending is None,'Invalid clarification')
        if capture:hist.append(snapshot())
        if status=='running' and t==cfg.budget:status='budget_exhausted'
    # One complete audit of the actual unchanged protocol, including every prefix
    # through its linear inspect() pass. Higher-order maximality is certified by
    # the scoped quotient derivation and explicit exhaustive equivalence tests.
    require(protocol.inspect(D)[0],'Full dialogue violates original protocol')
    require((status=='success')==bool(protocol.is_well_formed(D) and all(v[1]>=cfg.threshold for v in vs) and len(covered)==c),'Terminal goal/property mismatch')
    cap=1 if cfg.strategy=='fixed_once' else 2;require(all(n<=cap for row in asked for n in row),'Item cap violated by quotient')
    lower,ceiling=bound(cfg,response)
    if status=='success':require(lower is not None and len(D)>=lower,'Necessary move bound contradicted')
    # Tokens uniquely determine actual moves through the fixed fixture, including
    # the lexicographic evidence representative. Hash their entire ordered sequence.
    digest=sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()
    result={'status':status,'success':status=='success','moves':len(D),'checks':check_count,'remedies':remedy_count,'presentations':counts['present'],'repeat_checks':sum(max(0,n-1) for row in asked for n in row),
            'positive':positive_count,'negative':negative_count,'unclassified':uncertain_count,'min_U':str(min(v[1] for v in vs)),'goals_reached':sum(v[1]>=cfg.threshold for v in vs),
            'negative_topics':sum(t is not None for t in negative_times),'recovered_topics':sum(recovered),'move_lower_bound':lower,'relaxed_ceiling':str(ceiling),'capacity_feasible':lower is not None,'trace_sha256':digest}
    if capture:return result,{'moves':[move_json(m) for m in D],'states':hist,'status':status}
    return result
