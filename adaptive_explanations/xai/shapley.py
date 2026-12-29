"""General exact Shapley reference and backwards-compatible synthetic computation API."""
from dataclasses import dataclass
from itertools import combinations
from math import factorial
from fractions import Fraction


def exact_interventional_shapley(predict, instance, background):
    """Finite-background interventional coalition game. Exponential in feature count."""
    instance=tuple(instance); background=tuple(tuple(r) for r in background); d=len(instance)
    if not d or not background or any(len(r)!=d for r in background): raise ValueError('Invalid background')
    def v(S):
        return sum(Fraction(str(predict(tuple(instance[j] if j in S else row[j] for j in range(d))))) for row in background)/len(background)
    values=[]
    for i in range(d):
        others=[j for j in range(d) if j!=i]
        total=Fraction()
        for k in range(d):
            w=Fraction(factorial(k)*factorial(d-k-1),factorial(d))
            for sub in combinations(others,k):
                S=set(sub); total+=w*(v(S|{i})-v(S))
        values.append(total)
    return v(set()),tuple(values),v(set(range(d)))

@dataclass(frozen=True)
class Computation:
    results: dict
    metadata: dict
    texts: dict
    claims: dict
    topic_claims: dict
    check_questions: dict
    positive_answers: dict
    negative_answers: dict
    topic_labels: dict


def synthetic_machine(backend='exact'):
    """Compatibility entry point returning the original computation data."""
    from adaptive_explanations.scenarios.synthetic_machine import compute_synthetic_machine
    return compute_synthetic_machine(backend)
