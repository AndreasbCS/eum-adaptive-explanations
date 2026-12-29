import unittest
from itertools import chain, combinations
from fractions import Fraction as F
from importlib.util import find_spec
from adaptive_explanations.core.eum import *


def subsets(items):
    return (frozenset(s) for n in range(len(items)+1) for s in combinations(items,n))

class EUMTests(unittest.TestCase):
    def test_manuscript_example(self):
        a={'x1','x2','x3','x4','x5'}
        o1=Observation(ObservationType.REQUEST,'re',1)
        o2=Observation(ObservationType.POSITIVE,'re',2)
        q=QBAF(a,{('x2','x3')},{('x1','x2'),('x4','x3'),('x5','x2')},dict(zip(sorted(a),['.4','.2','.5','.8','.6'])))
        M=UserModel(q,{'fa','re'},{o1,o2},{1,2},{'fa':'x1'},{'re':'x2'},{'re':'x3'},{o1:'x4',o2:'x5'})
        self.assertTrue(M.is_eum())
        self.assertEqual(dfquad(q),{a:F(v) for a,v in zip(sorted(a),['.4','.808','.496','.8','.6'])})
        self.assertNotEqual(M.minimal(),M) # Cross-topic support not required by KU.

    def test_six_dependencies(self):
        m=full_minimal_eum({'c'},{1})
        self.assertEqual(len(m.q.attacks),2)
        self.assertEqual(len(m.q.supports),4)
        self.assertTrue(m.is_eum())
        for name in ('attacks','supports'):
            for edge in getattr(m.q,name):
                q=QBAF(m.q.arguments,m.q.attacks-{edge} if name=='attacks' else m.q.attacks,m.q.supports-{edge} if name=='supports' else m.q.supports,m.q.base)
                candidate=UserModel(q,m.topics,m.observations,m.times,m.know,m.und,m.need,m.obs)
                self.assertFalse(candidate.is_eum())
                self.assertEqual(candidate.minimal(),m)

    def test_all_induced_subsets(self):
        m=full_minimal_eum({'c'},{1})
        for active in subsets(sorted(m.q.arguments)):
            induced=m.induce(active)
            self.assertTrue(induced.is_eum())
            self.assertEqual(induced.q.arguments,active)
            self.assertFalse(induced.q.attacks & induced.q.supports)
            self.assertEqual(len(induced.q.topological_order()),len(active))
            self.assertTrue(all(0<=v<=1 for v in dfquad(induced.q).values()))
            self.assertEqual(induced.topics,m.topics)
            self.assertEqual(induced.observations,m.observations)

    def test_minimality_exhaustive_on_three_arguments(self):
        q=QBAF({'k','u','n'},set(),set(),{'k':0,'u':0,'n':0})
        m=UserModel(q,{'c'},set(),{1},{'c':'k'},{'c':'u'},{'c':'n'},{}).minimal()
        edges=[(a,b) for a in q.arguments for b in q.arguments if a!=b]
        # Enumerate actual EUM validation over every relation pair without self-loops.
        valid=0
        for a in subsets(edges):
            for s in subsets(edges):
                candidate=UserModel(QBAF(q.arguments,a,s,q.base),m.topics,m.observations,m.times,m.know,m.und,m.need,m.obs)
                required=(('u','n') in a and ('k','u') in s)
                self.assertEqual(candidate.is_eum(),required)
                if required:
                    valid+=1
                    self.assertLessEqual(m.q.attacks,a)
                    self.assertLessEqual(m.q.supports,s)
                    self.assertEqual(candidate.minimal(),m)
        self.assertEqual(valid,1024)
        self.assertEqual(m.q.attacks,{('u','n')}); self.assertEqual(m.q.supports,{('k','u')})

    def test_dfquad_against_independent_recursive_formula(self):
        import random
        from functools import lru_cache
        rng=random.Random(137)
        for _ in range(150):
            args=[str(i) for i in range(rng.randrange(1,9))]; a=set(); s=set()
            for i,x in enumerate(args):
                for y in args[i+1:]:
                    relation=rng.randrange(3)
                    if relation==1: a.add((x,y))
                    if relation==2: s.add((x,y))
            q=QBAF(args,a,s,{x:F(rng.randrange(11),10) for x in args})
            @lru_cache(None)
            def ref(x):
                support=F(0); attack=F(0)
                for u,v in s:
                    if v==x: support=support+ref(u)-support*ref(u)
                for u,v in a:
                    if v==x: attack=attack+ref(u)-attack*ref(u)
                return q.base[x]*(1-attack+support) if attack>=support else q.base[x]+(1-q.base[x])*(support-attack)
            self.assertEqual(dfquad(q),{x:ref(x) for x in args})

    def test_activation_monotone_idempotent(self):
        m=full_minimal_eum({'c'},{1,2,3})
        start=m.initial(set(m.know.values())|set(m.und.values())|set(m.need.values()))
        obs=[Observation(ObservationType.REQUEST,'c',1),Observation(ObservationType.POSITIVE,'c',2),Observation(ObservationType.NEGATIVE,'c',3)]
        states=[start]
        for o in obs:
            states.append(m.apply(states[-1],{o}))
            self.assertEqual(m.apply(states[-1],{o}),states[-1])
        self.assertEqual(len(states[-1].q.arguments-start.q.arguments),3)
        self.assertEqual(dfquad(states[0].q)['U:c'],F('.52'))
        self.assertEqual(dfquad(states[1].q)['N:c'],F('.64'))
        self.assertEqual(dfquad(states[2].q)['N:c'],F('.496'))
        with self.assertRaises(ValueError): m.initial({m.obs[obs[0]]})
        with self.assertRaises(ValueError): m.apply(states[-1],{Observation(ObservationType.REQUEST,'c',99)})

    def test_invalid_mappings_and_scores(self):
        with self.assertRaises(ValueError): QBAF({'a'},set(),set(),{'a':2})
        q=QBAF({'a'},set(),set(),{'a':0})
        with self.assertRaises(ValueError): UserModel(q,{'c'},set(),{1},{'c':'a'},{'c':'a'},{},{})
        with self.assertRaises(ValueError): UserModel(q,{'c','d'},set(),{1},{'c':'a','d':'a'},{},{},{})
        with self.assertRaises(ValueError): UserModel(q,{'c'},set(),{1},{'d':'a'},{},{},{})
        with self.assertRaises(ValueError): dfquad(QBAF({'a'},{('a','a')},set(),{'a':0}))

    @unittest.skipUnless(find_spec('qbaf'), 'QBAF-Py not installed; integration not verified')
    def test_external_backend(self):
        m=full_minimal_eum({'c'},{1})
        for active in subsets(sorted(m.q.arguments)):
            q=m.induce(active).q
            expected,got=dfquad(q),qbaf_py_dfquad(q)
            self.assertEqual(set(expected),set(got))
            for a in expected: self.assertAlmostEqual(float(expected[a]),got[a],places=10)
