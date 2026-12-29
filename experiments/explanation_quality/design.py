"""Frozen experimental design. No outcomes enter profile or case selection."""
from hashlib import sha256
from random import Random
from dataclasses import dataclass, asdict
from fractions import Fraction
from sklearn.datasets import load_iris
from experiments.iris.iris_benchmark_cases import folds
from experiments.iris.iris_benchmark import case_name
from experiments.iris.iris_benchmark_user import draw, success_draw
from experiments.iris.iris_task_bank import decode_presentation
from experiments.iris.iris_task_evaluation import jsonable

SCHEMA="iris_explanation_quality_v1"
POLICIES=("adaptive","static","fixed_single_pass","ewma","check_and_retry","llm_selector")
CONDITIONS=("informative","withheld")
LABELS={"adaptive":"Adaptive","static":"Static","fixed_single_pass":"Fixed single-pass",
        "ewma":"EWMA","check_and_retry":"Check-and-retry","llm_selector":"LLM selector"}
SCOPE=(
    "Held-out Iris task utility for synthetic public-fact recipients with heterogeneous interests, prior exposure, "
    "acquisition and confirmation noise. All policies share finite grounded bank, public declared goal topics, opening "
    "order, assessment cap and formal horizon. Prior facts originate only in pre-session public materials; synthetic "
    "recipient has no private task answers or EUM access. Withheld replaces confirmations with legal unclassified "
    "answers; it does not mask user requests or fabricate binary responses. This estimates the value of informative "
    "rather than unavailable confirmations, not the value of user feedback in general. Goal attainment is diagnostic "
    "for adaptive only; all common outcomes are independent of EUM strength. Topic-tag CSR is a restricted analogy "
    "to concept-level feedback satisfaction; omitted topics are not opened and protocol prevents presenting them "
    "as topics (cross-topic facts can still appear). Prior compatibility is semantic fact overlap, not human coherence. "
    "No measures of real user comprehension or preference satisfaction. Case-bootstrap intervals are descriptive, "
    "conditional on simulator, overlapping fitted folds and single selector snapshot. All completed matched cases "
    "included; no primary significance tests."
)

def make_plan(mode="overnight",profiles=None,budget=48,seed=20261227,backend="exact",
              model="gpt-4.1-mini-2025-04-14",include_llm=True,cases_per_stratum=None):
    if mode not in ("smoke","pilot","overnight"):raise ValueError("Unknown mode")
    n={"smoke":1,"pilot":2,"overnight":10}[mode] if cases_per_stratum is None else cases_per_stratum
    p={"smoke":1,"pilot":4,"overnight":4}[mode] if profiles is None else profiles
    if not 1<=n<=10 or not 1<=p<=64 or not 8<=budget<=120:raise ValueError("Invalid cases/profiles/budget")
    ds=load_iris()
    fs=folds(1,5,1729)
    strata=[]
    for f in fs:
        for cls in range(3):
            ids=[i for i in f.test if ds.target[i]==cls]
            rng=Random(draw((seed,),"case_order",f.fold,cls));rng.shuffle(ids)
            strata.append((f,cls,ids[:n]))
    cases=[]
    # Interleave fold/class strata for useful interrupted prefixes.
    for j in range(n):
        for f,cls,ids in strata:
            i=ids[j];cases.append(dict(id=case_name(f,i),case_index=i,repeat=f.repeat,fold=f.fold,
                actual_class=str(ds.target_names[cls]),train=list(f.train),test=list(f.test),
                audit=(j==0 and cls==0)))
    policies=list(POLICIES if include_llm else POLICIES[:-1])
    return dict(schema=SCHEMA,mode=mode,seed=seed,profiles_per_case=p,budget=budget,threshold="4/5",
            xai_backend=backend,model=model if include_llm else None,policies=policies,
            conditions=list(CONDITIONS),cases=cases,planned_trials=len(cases)*p*len(policies)*2,
            bootstrap_reps=2000,primary_outcome="context_quality_auc (uniform formal move budget)",
            primary_feedback_outcome="paired informative-minus-withheld context_gain_auc",
            scope=SCOPE,design_ranges=dict(acquisition=[.20,.85],noise=[0,.25],prior=[0,.75]),
            execution_order="Complete all profiles, policies and conditions per case. Interleaved fold/class case order.")

@dataclass(frozen=True)
class Profile:
    id:str
    key:tuple
    acquisition:str
    noise:str
    prior:str
    requested:tuple
    weights:dict
    omitted:tuple
    revisit:str|None
    goal_style:str

def _stratum(key,axis,slot,n,low,high):
    order=list(range(n));Random(draw(key,"latin",axis)).shuffle(order)
    j=draw((*key,slot),"jitter",axis)/2**64
    return str(Fraction(round((low+(high-low)*(order[slot]+j)/n)*10000),10000))

def profiles_for(spec,case,plan):
    topics=tuple(spec.topic_ids);n=plan["profiles_per_case"]
    base=(plan["seed"],case["repeat"],case["fold"],case["case_index"])
    for j in range(n):
        k=(*base,j)
        order=tuple(sorted(topics,key=lambda c:draw(k,"interest",c)))
        style=("focused","selective","broad")[(case["case_index"]+j)%3]
        count=1 if style=="focused" else max(1,(len(topics)+1)//2) if style=="selective" else len(topics)
        req=order[:count]
        # Priorities fixed before any dialogue; highest-priority topic opened first.
        weights={c:len(req)-i for i,c in enumerate(req)}
        yield Profile(f"p{j:03d}",k,_stratum(base,"acq",j,n,.20,.85),
            _stratum(base,"noise",j,n,0,.25),_stratum(base,"prior",j,n,0,.75),
            req,weights,tuple(c for c in topics if c not in req),
            req[draw(k,"revisit_topic")%len(req)] if draw(k,"revisit")%2==0 else None,style)

def public_prior(spec,profile):
    """Prior exposure to public, displayed templates, never private answers."""
    facts={}
    for text in spec.claims:
        for k,v in decode_presentation(text).items():
            if k in facts and facts[k]!=v:raise ValueError("Conflicting public evidence")
            facts[k]=v
    return {k:v for k,v in sorted(facts.items()) if success_draw(profile.prior,profile.key,"prior",k)}
