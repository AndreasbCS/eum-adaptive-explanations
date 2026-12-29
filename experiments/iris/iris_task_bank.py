"""Private, independently scored transfer tasks and a public presentation decoder.

The decoder accepts only the pinned human-readable presentation templates; it
does not recover other facts from the move's acquired-evidence superset.
The solver's public question objects contain no reference answers.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import re
from typing import Any

FEATURES = ("sepal length", "sepal width", "petal length", "petal width")
# The original benchmark deliberately renders probability and contribution
# values to 0.1 percentage points. Use an error bound consistent with this.
ROUNDING_PP = Fraction(1, 20)
NUM = r"[+-]?\d+(?:\.\d+)?"


def canonical_feature(name):
    name=name.removesuffix(" (cm)")
    if name not in FEATURES:
        raise ValueError(f"Unknown feature {name}")
    return name


def decode_presentation(text):
    """Read only explicitly conveyed facts from the actual utterance.

    Case-specific numerical knowledge is rounded exactly as shown in the
    transcript. Remedial cues are not interpreted as additional numeric facts.
    All variants are controlled templates; unknown templates fail closed.
    """
    facts={}
    # The reference template reveals all four contributions. Reusing these
    # facts across topics is intentional, unlike per-topic latent switches.
    ref=re.search(r"For this flower, the model probability of (\w+) is approximately ("+NUM+r")%\. The selected training-reference probability is ("+NUM+r")%\.",text)
    if ref:
        facts.update(target=ref[1],prediction=Fraction(ref[2]),baseline=Fraction(ref[3]))
        for feature in FEATURES:
            m=re.search(re.escape(feature)+r": ("+NUM+r") pp",text)
            if not m:raise ValueError("Reference utterance omitted a feature")
            facts["phi:"+feature]=Fraction(m[1])
        if "adding the four contributions to the reference reconstructs the case probability" in text:
            facts["additive_rule"]=True
        if "not causal effects" in text:
            facts["attribution_noncausal"]=True
        if "training-reference probability" in text:
            facts["reference_training"]=True
        return facts
    feature=re.search(r"For (sepal length|sepal width|petal length|petal width), the contribution to the model probability of (\w+) is about ("+NUM+r") percentage points\.",text)
    if feature:
        facts["target"]=feature[2];facts["phi:"+feature[1]]=Fraction(feature[3])
        if "not a causal effect" in text:
            facts["attribution_noncausal"]=True
        return facts
    cf=re.search(r"For the hypothetical model input, change (.*?); keep other measurements fixed\. The model probability of (\w+) (?:decreases|increases|does not change), from about ("+NUM+r")% to ("+NUM+r")%\.",text)
    if cf:
        edits=[]
        for part in cf[1].split("; "):
            m=re.fullmatch(r"(sepal length|sepal width|petal length|petal width) ("+NUM+r") to ("+NUM+r") cm",part)
            if not m:raise ValueError("Malformed counterfactual substitution")
            edits.append((m[1],Fraction(m[2]),Fraction(m[3])))
        if not edits or len({e[0] for e in edits})!=len(edits):raise ValueError("Invalid substitutions")
        # Receiving the tuple is one structural fact, separate from the input
        # and output probabilities.
        facts.update(target=cf[2],prediction=Fraction(cf[3]),
                     cf_probability=Fraction(cf[4]),cf_edits=tuple(edits))
        if "not a biological or causal intervention" in text:facts["cf_noncausal"]=True
        return facts
    raise ValueError("Unrecognized PRESENT utterance")


@dataclass(frozen=True)
class Query:
    """Public task: wording, operation, input names and answer format only."""
    id: str
    group: str
    prompt: str
    operation: str
    inputs: tuple[str,...]
    answer_type: str


@dataclass(frozen=True)
class Task:
    query: Query
    expected: Any
    tolerance: Fraction = Fraction(0)
    # A task may be excluded from a primary outcome if true comparisons
    # are not identifiable at the precision given in the transcript.


def solve(query, knowledge):
    """Deterministic, abstaining solver. No case/evaluator/ground-truth access."""
    if any(k not in knowledge for k in query.inputs):return None
    v=[knowledge[k] for k in query.inputs]
    op=query.operation
    if op=="read":return v[0]
    if op=="sign":return "positive" if v[0]>0 else "negative" if v[0]<0 else "zero"
    if op=="absolute":return abs(v[0])
    if op=="difference":return v[0]-v[1]
    if op=="sum":return sum(v)
    if op=="reconstruct":return sum(v[:-1]) if v[-1] is True else None
    if op=="compare":return "first" if v[0]>v[1] else "second" if v[0]<v[1] else "equal"
    if op=="max_abs":return tuple(FEATURES[i] for i,a in enumerate(v) if abs(a)==max(map(abs,v)))
    if op=="changed":return tuple(sorted(e[0] for e in v[0]))
    if op=="change_count":return len(v[0])
    if op=="causal":return "no" if v[0] is True else None
    if op=="reference":return "training reference" if v[0] is True else None
    raise ValueError(f"Unknown reasoning operation: {op}")


def correct(task, answer):
    """Strict, deterministic grading; abstentions are incorrect."""
    if answer is None:return False
    expected=task.expected
    if isinstance(expected,Fraction):
        try:return abs(Fraction(str(answer))-expected)<=task.tolerance
        except (ValueError,TypeError,ZeroDivisionError,OverflowError):return False
    if isinstance(expected,tuple):
        if not isinstance(answer,(list,tuple)):return False
        return len(answer)==len(expected) and tuple(sorted(map(str,answer)))==tuple(sorted(map(str,expected)))
    if isinstance(expected,int) and not isinstance(expected,bool):
        if isinstance(answer,bool):return False
        try:return Fraction(str(answer))==expected
        except (ValueError,TypeError,ZeroDivisionError,OverflowError):return False
    return isinstance(answer,str) and answer.strip().lower()==str(expected).lower()


def task_bank(spec,fitted):
    """Compute answers separately from decoding utterances or learner state.

    Direct model predictions for probabilities/counterfactuals, exact registered
    finite-background Shapley values for attribution tasks. Discrete comparisons
    near rounding ambiguity are excluded a priori, not based on outcomes.
    """
    ds,model,_,prov,_=fitted
    md=spec.metadata; row=md["instance"]; edited=md["counterfactual"]["modified_input"]
    i=md["target_class"]
    if md["case_index"] not in prov["test_indices"]:raise ValueError("Invalid evaluation split")
    # Ground truth uses independently evaluated predictions, NOT decoder output.
    original=Fraction(str(float(model.predict_proba([row])[0,i])))*100
    after=Fraction(str(float(model.predict_proba([edited])[0,i])))*100
    target=str(ds.target_names[int(model.predict([row])[0])])
    op=spec.evidence_registry.execution("local_attribution").output.result_data
    phi={canonical_feature(d["feature"]):Fraction(d["contribution"])*100 for d in op["contributions"]}
    baseline=Fraction(op["baseline"])*100
    if abs(baseline+sum(phi.values())-original)>Fraction(1,10**8):
        raise ValueError("Attribution and direct prediction disagree")
    edits=tuple(sorted(FEATURES[j] for j,(a,b) in enumerate(zip(row,edited)) if a!=b))
    tasks=[]
    def add(id,group,prompt,operation,inputs,expected,tolerance=Fraction(0),answer_type="text"):
        tasks.append(Task(Query(id,group,prompt,operation,tuple(inputs),answer_type),expected,tolerance))
    def number(id,group,prompt,operation,inputs,expected,tol=ROUNDING_PP):
        add(id,group,prompt,operation,inputs,expected,tol+Fraction(1,10**8),"number")
    all_phi=tuple("phi:"+n for n in FEATURES)
    add("class","reference","What is the class predicted by the model?","read",("target",),target)
    number("prediction","reference","What probability (%) does the model assign to its predicted class?","read",("prediction",),original)
    number("reference","reference","What is the reference probability (%)?","read",("baseline",),baseline)
    number("reconstruction","reference","Using the reference and the four contributions, reconstruct the predicted probability (%).","reconstruct",("baseline",*all_phi,"additive_rule"),original,5*ROUNDING_PP)
    number("total_shift","reference","By how many percentage points is the prediction above or below the reference? Give a signed value.","difference",("prediction","baseline"),original-baseline,2*ROUNDING_PP)
    add("reference_meaning","reference","Does the reference describe this individual or the training reference? Answer 'training reference' or 'individual'.","reference",("reference_training",),"training reference")
    # Distinct feature comparisons require reasoning over the known numbers.
    for j,k in enumerate(FEATURES):
        group=f"feature_{j}" if f"feature_{j}" in spec.topic_ids else "reference"
        x=phi[k]; inp="phi:"+k
        number(f"value_{j}",group,f"What is the signed contribution of {k} (percentage points)?","read",(inp,),x)
        number(f"magnitude_{j}",group,f"What is the absolute contribution of {k} (percentage points)?","absolute",(inp,),abs(x))
        # Near-zero signed values are ambiguous after display rounding.
        if x==0 or abs(x)>ROUNDING_PP:
            add(f"sign_{j}",group,f"Is the contribution of {k} positive, negative or zero?","sign",(inp,),"positive" if x>0 else "negative" if x<0 else "zero")
    for j,k in combinations(range(4),2):
        a,b=FEATURES[j],FEATURES[k];d=phi[a]-phi[b]
        # Include exact ties if both values are exactly equal. Exclude cases
        # whose ordering could be obscured by the two rounded measurements.
        if abs(d)>2*ROUNDING_PP or d==0:
            add(f"compare_{j}_{k}","transfer",f"Which signed contribution is greater: first ({a}) or second ({b}), or equal?","compare",("phi:"+a,"phi:"+b),"first" if d>0 else "second" if d<0 else "equal")
        number(f"combined_{j}_{k}","transfer",f"What is the combined signed contribution of {a} and {b} (percentage points)?","sum",("phi:"+a,"phi:"+b),phi[a]+phi[b],2*ROUNDING_PP)
    mx=max(map(abs,phi.values())); winners=tuple(n for n,v in phi.items() if abs(v)==mx)
    if all(abs(abs(v)-mx)>2*ROUNDING_PP for n,v in phi.items() if n not in winners):
        add("largest_absolute","transfer","Which feature(s) have the greatest absolute contribution? Give a list, including any ties.","max_abs",all_phi,winners,answer_type="list")
    add("attribution_causal","reference","Do these attribution values establish causal effects? Answer yes or no.","causal",("attribution_noncausal",),"no")
    number("cf_prediction","counterfactual","What is the probability (%) of the original predicted class after the described hypothetical modifications?","read",("cf_probability",),after)
    number("cf_difference","counterfactual","What is the signed probability change (after minus before, percentage points) for the original predicted class?","difference",("cf_probability","prediction"),after-original,2*ROUNDING_PP)
    add("cf_features","counterfactual","Which features are modified in the described hypothetical input? Give a list.","changed",("cf_edits",),edits,answer_type="list")
    add("cf_count","counterfactual","How many feature values are modified?","change_count",("cf_edits",),len(edits),answer_type="integer")
    add("cf_causality","counterfactual","Does evaluating the hypothetical input establish a biological causal intervention? Answer yes or no.","causal",("cf_noncausal",),"no")
    number("cf_vs_reference","transfer","How far above or below the training-reference probability is the original class probability at the modified input (signed percentage points)?","difference",("cf_probability","baseline"),after-baseline,2*ROUNDING_PP)
    number("shift_after_combined","transfer","Add the four original contributions and the signed counterfactual change (after minus original prediction). Give the result in percentage points.","sum",(*all_phi,"cf_probability","negative_prediction"),after-baseline,6*ROUNDING_PP)
    # 'negative_prediction' is a derived public fact, not an oracle answer.
    if len({t.query.id for t in tasks})!=len(tasks) or not all(any(t.query.group==c for t in tasks) for c in spec.topic_ids):
        raise ValueError("Task bank lacks unique ids or topic coverage")
    return tuple(tasks)


def public_knowledge(facts):
    """Derived facts are deterministic transformations of retained public values."""
    k=dict(facts)
    if "prediction" in k:k["negative_prediction"]=-k["prediction"]
    return k


def score(tasks,answers,topics):
    marks={t.query.id:int(correct(t,answers.get(t.query.id))) for t in tasks}
    topic_scores={c:sum(marks[t.query.id] for t in tasks if t.query.group==c)/sum(t.query.group==c for t in tasks) for c in topics}
    transfer=[marks[t.query.id] for t in tasks if t.query.group=="transfer"]
    # Primary accuracy gives equal weight to all declared external tasks.
    return {"accuracy":sum(marks.values())/len(tasks),"transfer":sum(transfer)/len(transfer),
            "topic_scores":topic_scores,"marks":marks,"answered":sum(answers.get(q) is not None for q in marks)/len(marks)}
