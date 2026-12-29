"""Decidable fragment: signed propositional atoms, sets interpreted conjunctively.
No external domain rules or closed-world inference are silently introduced.
"""
from dataclasses import dataclass

@dataclass(frozen=True, order=True)
class Literal:
    atom: str
    positive: bool = True
    def __post_init__(self):
        if not isinstance(self.atom,str) or not self.atom.strip() or type(self.positive) is not bool:
            raise ValueError("Invalid literal")
    def negated(self):
        return Literal(self.atom, not self.positive)
    def __str__(self):
        return self.atom if self.positive else f"NOT {self.atom}"


def satisfiable(evidence):
    evidence = frozenset(evidence)
    return not any(p.negated() in evidence for p in evidence)


def entails(evidence, claim):
    # Classical entailment in the signed-literal fragment, including explosion.
    # The separate faithfulness predicate excludes inconsistent evidence.
    return claim in evidence or not satisfiable(evidence)
