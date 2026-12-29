import unittest
from itertools import product
from adaptive_explanations.core.dialogue import *
from adaptive_explanations.core.eum import full_minimal_eum
from adaptive_explanations.core.logic import *

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.p=Literal('p'); self.v=Vocabulary({'c','d'},{'v'},{'op':{self.p},'other':{self.p}},{self.p},{'c':{'op'},'d':{'other'}})
        self.protocol=DialogueProtocol(self.v)
        self.open=Move(Agent.UA,Kind.OPEN,'c'); self.close=Move(Agent.XA,Kind.CLOSE,'c')
        self.compute=Move(Agent.XA,Kind.COMPUTE,operation='op')
        self.present=Move(Agent.XA,Kind.PRESENT,'c','v',{self.p})
        self.check=Move(Agent.XA,Kind.CHECK,'c','v'); self.answer=Move(Agent.UA,Kind.ANSWER,'c','v')
    def test_manuscript_protocol(self):
        seq=(self.open,self.compute,self.present,self.check,self.answer,self.close)
        self.assertTrue(self.protocol.is_well_formed(seq))
        for i in range(len(seq)):
            self.assertTrue(self.protocol.is_valid_prefix(seq[:i]))
            self.assertFalse(self.protocol.is_well_formed(seq[:i]))
        for seq in [(self.compute,), (self.open,self.present), (self.open,self.answer), (self.open,self.check,self.compute), (self.open,self.close,self.present), (self.open,self.check,Move(Agent.UA,Kind.ANSWER,'d','v'))]:
            self.assertFalse(self.protocol.is_valid_prefix(seq))
    def test_literal_rules_not_silently_strengthened(self):
        open2=Move(Agent.UA,Kind.OPEN,'c'); close_d=Move(Agent.XA,Kind.CLOSE,'d')
        clarification=Move(Agent.XA,Kind.CLARIFY,'c','v')
        self.assertTrue(self.protocol.is_well_formed((self.open,clarification,open2,clarification,Move(Agent.UA,Kind.CLOSE,'c'),close_d)))
        self.assertTrue(self.protocol.is_well_formed((self.open,self.compute,self.present,self.check,Move(Agent.UA,Kind.CLOSE,'c'))))
        self.assertTrue(self.protocol.is_valid_prefix((self.open,self.compute,self.present,self.close,self.compute)))
    def test_extract(self):
        m=full_minimal_eum({'c','d'},range(1,8)); o=Observation(ObservationType.POSITIVE,'c',3)
        self.assertEqual(validate_extraction((self.open,self.check,self.answer),{o},m),{o})
        for D, obs in [((self.open,self.check),{Observation(ObservationType.REQUEST,'c',2)}),((self.open,self.check,self.answer),{Observation(ObservationType.POSITIVE,'d',3)}),((self.open,Move(Agent.XA,Kind.CLARIFY,'c','v'),self.answer),{o}),((self.open,self.check,self.answer),{Observation(ObservationType.POSITIVE,'c',2)})]:
            with self.assertRaises(ValueError): validate_extraction(D,obs,m)
    def test_logic(self):
        p=self.p
        self.assertTrue(satisfiable({p})); self.assertTrue(entails({p},p))
        self.assertFalse(entails({p},p.negated())); self.assertFalse(satisfiable({p,p.negated()}))
    def test_independent_protocol_oracle(self):
        # Literal transcription of the seven conditions, separate from open-set algorithm.
        def oracle(D):
            if not D or D[0].agent!=Agent.UA or D[0].kind!=Kind.OPEN or D[-1].kind!=Kind.CLOSE: return False
            for t,m in enumerate(D):
                if m.kind in {Kind.OPEN,Kind.ASK}:
                    if not any(z.agent==Agent.XA and z.kind in {Kind.PRESENT,Kind.CLARIFY} and z.topic==m.topic and all(w.kind==Kind.COMPUTE and w.operation in self.v.ops[m.topic] for w in D[t+1:j]) for j,z in enumerate(D) if j>t): return False
                if m.kind not in {Kind.COMPUTE,Kind.OPEN,Kind.CLOSE}:
                    if not any(z.kind==Kind.OPEN and z.topic==m.topic and not any(w.kind==Kind.CLOSE and w.topic==m.topic for w in D[i+1:t]) for i,z in enumerate(D[:t])): return False
                if m.kind==Kind.PRESENT:
                    evidence=set().union(*(self.v.results[z.operation] for z in D[:t] if z.kind==Kind.COMPUTE))
                    if not m.evidence or not m.evidence<=evidence: return False
                if m.kind==Kind.ANSWER and not (t and D[t-1].kind in {Kind.CHECK,Kind.CLARIFY} and D[t-1].topic==m.topic): return False
                if m.kind in {Kind.CHECK,Kind.CLARIFY} and not(t+1<len(D) and D[t+1].agent==Agent.UA): return False
                if m.kind==Kind.OPEN and t<len(D)-1 and not any(z.kind==Kind.CLOSE and z.topic==m.topic for z in D[t+1:]): return False
            return True
        small=[self.open,self.close,self.compute,self.present,self.check,self.answer,Move(Agent.UA,Kind.OPEN,'d'),Move(Agent.XA,Kind.CLOSE,'d')]
        for n in range(1,5):
            for D in product(small,repeat=n):
                self.assertEqual(self.protocol.is_well_formed(D),oracle(D))
                if self.protocol.is_valid_prefix(D):
                    # Constructive witness that valid prefixes actually extend.
                    _,opened,_=self.protocol.inspect(D)
                    pending=next((m for m in reversed(D) if m.kind!=Kind.COMPUTE),None)
                    response=(Move(Agent.XA,Kind.CLARIFY,pending.topic,'v'),) if pending and pending.kind in {Kind.OPEN,Kind.ASK} else ()
                    suffix=tuple(Move(Agent.UA,Kind.CLOSE,c) for c in sorted(opened))
                    if not suffix and D[-1].kind!=Kind.CLOSE: suffix=(self.close,)
                    self.assertTrue(oracle(D+response+suffix))

    def test_request_responsiveness_and_nested_topics(self):
        d=Move(Agent.UA,Kind.OPEN,'d'); d_compute=Move(Agent.XA,Kind.COMPUTE,operation='other')
        d_present=Move(Agent.XA,Kind.PRESENT,'d','v',{self.p})
        ask=Move(Agent.UA,Kind.ASK,'d','v'); clarify=Move(Agent.XA,Kind.CLARIFY,'d','v')
        pre=(self.open,self.compute,self.present,d)
        for forbidden in (self.present,self.close,self.compute,self.check,d,ask):
            self.assertFalse(self.protocol.is_valid_prefix(pre+(forbidden,)),forbidden)
        self.assertTrue(self.protocol.is_valid_prefix(pre+(d_compute,d_compute)))
        self.assertFalse(self.protocol.is_valid_prefix(pre+(d_compute,self.compute)))
        self.assertFalse(self.protocol.is_valid_prefix(pre+(d_compute,self.present)))
        self.assertEqual(self.protocol.inspect(pre+(d_compute,d_present))[1],{'c','d'})
        # Prior evidence is shared and may immediately support the new topic.
        self.assertTrue(self.protocol.is_valid_prefix(pre+(d_present,)))
        pre=pre+(d_present,ask)
        self.assertFalse(self.protocol.is_valid_prefix(pre+(self.present,)))
        self.assertTrue(self.protocol.is_well_formed(pre+(clarify,Move(Agent.UA,Kind.CLOSE,'c'),Move(Agent.XA,Kind.CLOSE,'d'))))
        self.assertTrue(self.protocol.is_well_formed(pre+(d_present,self.close,Move(Agent.XA,Kind.CLOSE,'d'))))
        # Outside a response, computations for other topics are still permitted.
        self.assertTrue(self.protocol.is_valid_prefix((self.open,self.compute,self.present,d_compute)))
        # Empty operation sets are formally allowed; clarification is still possible.
        v=Vocabulary({'c'},{'v'},{'op':{self.p}},{self.p},{'c':set()})
        protocol=DialogueProtocol(v)
        self.assertFalse(protocol.is_valid_prefix((self.open,self.compute)))
        self.assertTrue(protocol.is_well_formed((self.open,Move(Agent.XA,Kind.CLARIFY,'c','v'),Move(Agent.UA,Kind.CLOSE,'c'))))
        for bad in ({}, {'c':{'unknown'}}, {'c':{'op'},'d':set()}):
            with self.assertRaises(ValueError): Vocabulary({'c'},{'v'},{'op':{self.p}},{self.p},bad)
