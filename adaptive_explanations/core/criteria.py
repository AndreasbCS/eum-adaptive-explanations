"""Exact manuscript criteria. Additional quality criteria must be explicit instantiations."""
from adaptive_explanations.core.engine import Criterion
from adaptive_explanations.core.dialogue import Agent,Kind
from adaptive_explanations.core.eum import ObservationType,dfquad,fraction


def completeness(audit_topics, theta, res, sigma=dfquad):
    topics=frozenset(audit_topics); theta=fraction(theta)
    if not 0<theta<=1: raise ValueError("Threshold must belong to (0,1]")
    def goal(s):
        values=sigma(s.M.q)
        return all(c in s.M.und and values[s.M.und[c]]>=theta for c in topics)
    def prefers(s,a,b):
        if a.kind==b.kind==Kind.COMPUTE:
            return not res[a.operation]<=s.K and res[b.operation]<=s.K
        if a.kind==b.kind==Kind.PRESENT and a.topic in topics and b.topic in topics and a.topic in s.M.need and b.topic in s.M.need:
            values=sigma(s.M.q)
            return values[s.M.need[a.topic]]>values[s.M.need[b.topic]]
        return False
    def covered(gamma):
        return topics<={m.topic for m in gamma.D if m.agent==Agent.XA and m.kind==Kind.PRESENT}
    return Criterion('completeness',goal,prefers,(("audit_topics_presented",covered),))


def actionability(co,cd,theta,preferred_moves,sigma=dfquad):
    preferred_moves=frozenset(preferred_moves); theta=fraction(theta)
    if not 0<theta<=1: raise ValueError("Threshold must belong to (0,1]")
    def positive(M,c,start,end):
        return any(o.kind==ObservationType.POSITIVE and o.topic==c and start<=o.time<=end for o in M.obs)
    def goal(s):
        return co in s.M.und and sigma(s.M.q)[s.M.und[co]]>=theta and positive(s.M,co,1,len(s.D))
    def prefers(s,a,b): return a in preferred_moves and b not in preferred_moves
    def contest(gamma): return positive(gamma.final.M,cd,gamma.start,gamma.start+len(gamma.D)-1)
    return Criterion('actionability',goal,prefers,(("contest_understood",contest),))
