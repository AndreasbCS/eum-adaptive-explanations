"""Execute actual formal dialogue transitions; external observer never selects moves."""
from collections import Counter
from time import perf_counter
from adaptive_explanations.core.dialogue import Agent,Kind,Move,Vocabulary
from adaptive_explanations.core.engine import Criterion,Status
from adaptive_explanations.core.criteria import completeness
from adaptive_explanations.core.eum import ObservationType
from experiments.iris.iris_benchmark_engine import CaseEngineFactory
from experiments.iris.iris_task_policies import ControlPolicy,estimate
from experiments.iris.iris_task_recipient import KnowledgeRecipient,RecipientParameters,public_checks
from experiments.iris.iris_task_bank import decode_presentation,public_knowledge,solve,correct
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_task_evaluation import jsonable
from experiments.iris_llm_policy.policy import GroundedLLMPolicy
from .design import public_prior

WITHHELD_TEXT="No assessment feedback is available."
LEGACY={"static":"static","fixed_single_pass":"fixed_no_eum","ewma":"numeric","check_and_retry":"reactive"}
METRICS=("context_utility","context_gain","worst_topic","all_requested_80","all_task_accuracy","transfer",
         "request_fulfilment","topic_coverage","topic_csr","topic_precision","present_effort","check_effort",
         "repeat_presentations","feedback_positive","feedback_negative","feedback_withheld",
         "prior_overlap","prior_conflicts","prior_compatibility","need_targeting","discretionary_presentations","unneeded_presentations","wrong_topic_presentations","known_api_calls","known_api_cost_usd")

class ExternalObserver:
    def __init__(self,tasks,spec,profile,prior):
        self.tasks=tuple(tasks);self.topics=tuple(spec.topic_ids);self.profile=profile;self.prior=dict(prior)
        self.groups={c:[i for i,t in enumerate(self.tasks) if t.query.group==c] for c in self.topics}
        self.transfer=[i for i,t in enumerate(self.tasks) if t.query.group=="transfer"]
        if any(not x for x in self.groups.values()) or not self.transfer:raise ValueError("Incomplete task bank")
        self.memo={};self.baseline=None
    def grade(self,user):
        key=user.fingerprint()
        if key not in self.memo:
            knowledge=public_knowledge(user.facts)
            marks=[int(correct(t,solve(t.query,knowledge))) for t in self.tasks]
            ts={c:sum(marks[i] for i in ids)/len(ids) for c,ids in self.groups.items()}
            self.memo[key]=(marks,ts,sum(marks)/len(marks),sum(marks[i] for i in self.transfer)/len(self.transfer))
        return self.memo[key]
    def snapshot(self,user,moves,counts,covered,fulfilled,overlap,conflicts,need_sum,need_n,api_calls,api_cost):
        m,ts,acc,transfer=self.grade(user);p=self.profile;req=set(p.requested)
        util=sum(p.weights[c]*ts[c] for c in req)/sum(p.weights.values())
        if self.baseline is None:self.baseline=util
        # Desired topics and omitted topics are deliberately separate. The
        # omission component is structural with the current protocol.
        coverage=len(req&covered)/len(req)
        csr=(len(req&covered)+len(set(p.omitted)-covered))/len(self.topics)
        return dict(t=moves,context_utility=util,context_gain=util-self.baseline,
            worst_topic=min(ts[c] for c in req),all_requested_80=int(all(ts[c]>=.8-1e-12 for c in req)),
            all_task_accuracy=acc,transfer=transfer,request_fulfilment=fulfilled/(len(req)+int(p.revisit is not None)),
            topic_coverage=coverage,topic_csr=csr,topic_precision=len(req&covered)/len(covered) if covered else None,
            present_effort=counts["present"],check_effort=counts["check"],repeat_presentations=counts["repeat_present"],
            feedback_positive=counts["positive"],feedback_negative=counts["negative"],feedback_withheld=counts["withheld"],
            prior_overlap=overlap,prior_conflicts=conflicts,prior_compatibility=(1-conflicts/overlap if overlap else None),
            need_targeting=(need_sum/need_n if need_n else None),discretionary_presentations=counts["discretionary_present"],
            unneeded_presentations=counts["unneeded_present"],wrong_topic_presentations=counts["wrong_topic_present"],
            known_api_calls=api_calls,known_api_cost_usd=api_cost,
            topic_scores=ts,task_marks="b"+"".join(map(str,m)))

def create_engine(factory,spec,profile,policy,budget,api):
    # Same original EUM and original strategy. Public audit topic set is a
    # context-specific instantiation of completeness, not a new inference rule.
    e,selector=factory.create("full")
    e.budget=min(budget,e.budget)
    # A neutral public utterance explicitly communicates absence of assessment
    # feedback, rather than a negative answer or possible signal of uncertainty.
    # It is vocabulary data for this experiment, not a new observation type.
    v=e.vocab
    extended=Vocabulary(v.topics,v.utterances|{WITHHELD_TEXT},v.results,v.evidence,v.ops)
    e.vocab=e.strategy.vocab=e.protocol.vocab=extended
    if policy=="adaptive":
        old=e.criterion
        goal=completeness(profile.requested,spec.threshold,e.vocab.results,e.semantics)
        e.criterion=e.strategy.criterion=Criterion(old.name,goal.goal,old.prefers,goal.properties)
        return e,selector,None
    if policy=="llm_selector":
        if api is None:raise ValueError("LLM selector requires trial API")
        control=GroundedLLMPolicy(e,spec,api);base=control.base
    else:
        control=base=ControlPolicy(e,spec,LEGACY[policy])
    required=set(profile.requested)
    e.criterion=e.strategy.criterion=Criterion("requested_topic_coverage",
        lambda s:required<=base.covered(s.D),lambda s,a,b:False,
        (("requested_topics_presented",lambda g:required<=base.covered(g.D)),))
    return e,None,control

def api_totals(api):
    if api is None:return 0,0.0
    from experiments.iris_llm.api import token_usage,usd
    from pathlib import Path
    import json
    # API receipts are trial-scoped and replayed; cost counts each used receipt once.
    count=len(api.used);total=0.
    for k in api.used:
        receipt=json.loads((api.path/(k+".json")).read_text(encoding="utf-8"))["body"]
        c=usd(token_usage(receipt["usage"]),api.ledger.rates)
        if c is None:return count,None
        total+=c
    return count,total

def execute(factory,spec,tasks,profile,policy,condition,budget,api=None,audit=False):
    if condition not in ("informative","withheld"):raise ValueError("Invalid feedback condition")
    start=perf_counter()
    # Cache entries are only shared inside an identical declared profile goal.
    factory.selector_cache["full"]={}
    e,selector,control=create_engine(factory,spec,profile,policy,budget,api)
    user=KnowledgeRecipient(public_checks(spec),profile.key,RecipientParameters(profile.acquisition,profile.noise))
    prior=public_prior(spec,profile);user.facts.update(prior)
    observer=ExternalObserver(tasks,spec,profile,prior)
    requests=[Move(Agent.UA,Kind.OPEN,c) for c in profile.requested]
    if profile.revisit is not None:requests.append(Move(Agent.UA,Kind.ASK,profile.revisit,spec.texts["request"]))
    counts=Counter();covered=set();seen=set();fulfilled=0;overlap=conflicts=0;next_request=0
    pending=None;feedback=[];snapshots=[];trace=[];audit_state=None;reason=None;need_sum=0.;need_n=0
    start_execute=perf_counter()
    def snap():
        calls,cost=api_totals(api)
        snapshots.append(observer.snapshot(user,len(e.state.D),counts,covered,fulfilled,overlap,conflicts,need_sum,need_n,calls,cost))
    snap()
    while e.outcome.status==Status.RUNNING:
        D=e.state.D
        schedule=(next_request<len(requests) and (not D or
            (D[-1].agent==Agent.XA and D[-1].kind in {Kind.PRESENT,Kind.CLARIFY} and e.protocol.pending_request(D) is None)))
        if schedule:
            m=requests[next_request];next_request+=1;pending=m.topic
            e.advance_user(m)
        elif D and D[-1].kind==Kind.CHECK:
            original,positive=user.answer(D[-1])
            m=original if condition=="informative" else Move(Agent.UA,Kind.ANSWER,original.topic,WITHHELD_TEXT)
            e.advance_user(m)
            observed={o.kind for o in e.gamma.observations[-1]}
            expected={ObservationType.POSITIVE if positive else ObservationType.NEGATIVE} if condition=="informative" else set()
            if observed!=expected:raise ValueError("Unexpected extracted feedback")
            counts["withheld" if condition=="withheld" else ("positive" if positive else "negative")]+=1
            feedback.append(dict(t=len(e.state.D),topic=m.topic,question=D[-1].utterance,
                                 would_be_positive=positive,delivered=m.utterance,condition=condition))
        elif e.forced_user():
            # Same predeclared user script as previous benchmark: no invented
            # clarification response or extra topic after planned requests.
            reason="no_further_scripted_user_request";e.abort();break
        else:
            if audit and audit_state is None and D and covered:
                audit_state=e.state
            m=e.strategy.select(e.state)
            if m is None:
                e.advance_explainer();reason="undefined_strategy";break
            if m.kind==Kind.CHECK and (m.topic,m.utterance) not in user.checks:
                reason="assessment_outside_public_bank";e.abort();break
            if m.kind==Kind.CHECK and counts["attempt:"+m.topic+"|"+m.utterance]>=spec.max_attempts:
                reason="assessment_cap";e.abort();break
            if not e.strategy.eligible(e.state,m):raise ValueError("Ineligible selected move")
            if e.advance_explainer()!=m:raise ValueError("Selector changed its decision")
            if m.kind==Kind.CHECK:counts["attempt:"+m.topic+"|"+m.utterance]+=1
            if m.kind==Kind.PRESENT:
                # Evaluate targeting solely against independently graded
                # pre-move gaps; never use this score to select a move.
                before=snapshots[-1]["topic_scores"]
                if before[m.topic]>=1-1e-12:counts["unneeded_present"]+=1
                if pending is None:
                    counts["discretionary_present"]+=1
                    _,opened,_=e.protocol.inspect(D)
                    gaps={c:profile.weights[c]*(1-before[c]) for c in opened if c in profile.weights}
                    best=max(gaps.values(),default=0.)
                    if best>1e-12:
                        need_sum+=gaps.get(m.topic,0.)/best;need_n+=1
                facts=decode_presentation(m.utterance)
                for k,v in facts.items():
                    if k in prior:overlap+=1;conflicts+=int(prior[k]!=v)
                user.present(m.utterance)
                if e.claims((m,))==spec.topic(m.topic).target_claims:covered.add(m.topic)
                else:counts["wrong_topic_present"]+=1
                if (m.topic,m.utterance) in seen:counts["repeat_present"]+=1
                seen.add((m.topic,m.utterance))
                if pending==m.topic:
                    if e.claims((m,))==spec.topic(m.topic).target_claims:fulfilled+=1
                    pending=None
            elif m.kind==Kind.CLARIFY and pending is not None:
                pending=None
        counts[m.kind.value]+=1
        trace.append(dict(move=move_json(m),observations=[dict(kind=o.kind.value,topic=o.topic,time=o.time)
                                                          for o in sorted(e.gamma.observations[-1],key=lambda o:(o.kind.value,o.topic,o.time))]))
        snap()
    gamma=e.gamma
    if len(trace)!=len(gamma.D) or len(snapshots)!=len(gamma.D)+1 or not e.protocol.is_valid_prefix(gamma.D) or not e.strategy.faithfulness(gamma):
        raise ValueError("Trace length, protocol or faithfulness audit failed")
    success=(e.outcome.status==Status.SUCCESS)
    if success!=(e.protocol.is_well_formed(gamma.D) and e.criterion.goal(e.state)
                 and all(f(gamma) for _,f in e.core_properties+e.criterion.properties)):
        raise ValueError("Terminal criterion mismatch")
    if condition=="withheld" and (counts["positive"] or counts["negative"]):raise ValueError("Feedback leakage")
    if counts["answer"]!=counts["positive"]+counts["negative"]+counts["withheld"]:raise ValueError("Feedback accounting mismatch")
    if audit:
        if any(s.M!=e.global_eum.model.induce(s.M.q.arguments) for s in gamma.states):raise ValueError("Induced graph mismatch")
        if selector is not None and audit_state is not None:selector.compare_exhaustive(e.strategy,audit_state)
    body=dict(policy=policy,condition=condition,profile_id=profile.id,scope=spec.evidence_registry.scope,
              status=e.outcome.status.value,stop_reason=reason or e.outcome.status.value,moves=len(gamma.D),
              declared_budget=budget,engine_budget=e.budget,formal_success=int(success) if policy=="adaptive" else None,
              coverage_success=int(set(profile.requested)<=covered),verified_prefix=True,faithful=True,
              sampled_graph_audit=bool(audit),prior_facts=jsonable(prior),feedback=feedback,trace=trace,
              snapshots=snapshots,receipts=dict(api.used) if api is not None else {},
              execution_seconds=perf_counter()-start_execute,setup_seconds=start_execute-start)
    body["trace_sha256"]=digest(dict(trace=trace,status=body["status"],snapshots=snapshots,feedback=feedback))
    return body
