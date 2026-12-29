"""Conformance to the amended eight-dependency definition, independent of ablations."""
import json
import unittest
from dataclasses import replace
from itertools import combinations
from importlib.util import find_spec

from adaptive_explanations.core.eum import (
    QBAF, UserModel, Observation, ObservationType as T, full_minimal_eum,
    with_temporal_observations, OBSERVATION_MODELS, NORMATIVE_PROFILE, profile_dependencies,
    ATTACK_DEPENDENCIES,
)


def subsets(items):
    items=tuple(items)
    for n in range(len(items)+1):
        for subset in combinations(items,n): yield frozenset(subset)


def initial_arguments(model):
    return set(model.know.values()) | set(model.und.values()) | set(model.need.values())


class NormativeEUMTests(unittest.TestCase):
    def test_normative_default_and_explicit_ablation(self):
        full=full_minimal_eum({'c'},{1,2,3})
        self.assertEqual(full.dependency_profile,NORMATIVE_PROFILE)
        self.assertEqual(set(profile_dependencies()),{'KU','UN','RN','PU','NU','DK','PEN','NEP'})
        self.assertTrue(full.is_eum())
        expected={
            'minimal':{'PEN','NEP'},'pen':{'NEP'},'nep':{'PEN'},'pen_nep':set(),
        }
        for mode,missing in expected.items():
            with self.subTest(mode=mode):
                m=full_minimal_eum({'c'},{1,2,3},observation_model=mode)
                self.assertEqual(m.dependency_profile,mode)
                self.assertEqual(m.minimal(mode),m)
                self.assertEqual(m.minimal(),full)
                self.assertEqual(set(m.missing_dependencies()),missing)
                self.assertEqual(m.is_eum(),not missing)
                self.assertTrue(m.conforms_to_profile())
                self.assertFalse(m.missing_dependencies(mode))
        with self.assertRaises(ValueError): full_minimal_eum({'c'},{1,2},observation_model='bad')
        with self.assertRaises(ValueError): replace(full,dependency_profile='bad')

    def test_each_of_eight_dependencies_is_necessary(self):
        g=full_minimal_eum({'c'},{1,2})
        for d in profile_dependencies():
            with self.subTest(dependency=d):
                edge=next(iter(g.dependency_edges[d]))
                q=replace(g.q,attacks=g.q.attacks-{edge}) if d in ATTACK_DEPENDENCIES else replace(g.q,supports=g.q.supports-{edge})
                m=replace(g,q=q)
                self.assertEqual(dict(m.missing_dependencies()),{d:frozenset({edge})})
                self.assertFalse(m.is_eum())
                self.assertFalse(m.conforms_to_profile())
                self.assertEqual(m.minimal(),g)
                # The missing edge is rejected at initialization, even when
                # neither of its observation endpoints is active yet.
                with self.assertRaises(ValueError): m.initial(initial_arguments(m))
                previous=g.initial(initial_arguments(g))
                with self.assertRaises(ValueError): m.apply(previous,set())

    def test_every_induced_subset_preserves_declared_profile(self):
        # Exhaustive 2^11 counterfactual subsets (3 user-property arguments,
        # four observation types at two times), for every treatment.
        for mode in OBSERVATION_MODELS:
            g=full_minimal_eum({'a'},{1,2},observation_model=mode)
            for active in subsets(g.q.arguments):
                m=g.induce(active)
                self.assertEqual(m.dependency_profile,mode)
                self.assertTrue(m.conforms_to_profile())
                self.assertEqual(m.q.attacks,{(a,b) for a,b in g.q.attacks if a in active and b in active})
                self.assertEqual(m.q.supports,{(a,b) for a,b in g.q.supports if a in active and b in active})
                self.assertEqual(m.minimal(mode),m)
                if mode==NORMATIVE_PROFILE:
                    self.assertTrue(m.is_eum())
        # An induced ablation can VACUOUSLY satisfy the amended definition:
        # no temporal dependency antecedents are true before observations arrive.
        baseline=full_minimal_eum({'c'},{1,2},observation_model='minimal')
        self.assertTrue(baseline.initial(initial_arguments(baseline)).is_eum())
        self.assertFalse(baseline.is_eum())

    def test_temporal_minimality_exhaustive_attack_candidates(self):
        # Four OBSERVATION arguments only, no K/U/N mappings, two times.
        # Independently derive the only two required edges.
        obs={Observation(k,'c',t):f'{k.value}:{t}' for k in (T.POSITIVE,T.NEGATIVE) for t in (1,2)}
        X=frozenset(obs.values())
        required={('positive:2','negative:1'),('negative:2','positive:1')}
        base=UserModel(QBAF(X,set(),set(),{a:'.6' for a in X}),{'c'},set(obs),{1,2},{},{},{},obs)
        minimum=base.minimal()
        self.assertEqual(minimum.q.attacks,required)
        self.assertFalse(minimum.q.supports)
        valid=0
        for attacks in subsets((a,b) for a in X for b in X if a!=b):
            m=replace(base,q=replace(base.q,attacks=attacks))
            expected=required <= attacks
            self.assertEqual(m.is_eum(),expected)
            if expected:
                valid+=1
                self.assertEqual(m.minimal(),minimum)
        self.assertEqual(valid,1024)

    def test_profile_cannot_change_mid_dialogue(self):
        normative=full_minimal_eum({'c'},{1,2})
        ablation=normative.minimal('minimal')
        p=normative.initial(initial_arguments(normative))
        q=ablation.initial(initial_arguments(ablation))
        self.assertEqual(p.q,q.q)
        self.assertNotEqual(p,q)
        o=Observation(T.POSITIVE,'c',1)
        with self.assertRaises(ValueError): normative.apply(q,{o})
        with self.assertRaises(ValueError): ablation.apply(p,{o})
        self.assertEqual(normative.apply(p,{o}).dependency_profile,NORMATIVE_PROFILE)
        self.assertEqual(ablation.apply(q,{o}).dependency_profile,'minimal')
        relabeled=replace(normative,dependency_profile='minimal')
        self.assertTrue(relabeled.is_eum())
        self.assertFalse(relabeled.conforms_to_profile())
        self.assertEqual(set(relabeled.unexpected_temporal_dependencies()),{'PEN','NEP'})
        with self.assertRaises(ValueError): relabeled.initial(initial_arguments(relabeled))
        with self.assertRaises(ValueError): with_temporal_observations(normative,'minimal')
        self.assertEqual(with_temporal_observations(ablation),normative)

    def test_eum_membership_is_not_acyclicity_or_disjointness(self):
        # Definition permits arbitrary additional edges: the structural
        # proposition is for the inclusion-minimal construction only.
        g=full_minimal_eum({'c'},{1,2})
        edge=next(iter(g.q.attacks))
        m=replace(g,q=replace(g.q,supports=g.q.supports|{edge}))
        self.assertTrue(m.is_eum())
        self.assertTrue(m.conforms_to_profile())
        self.assertNotEqual(m,m.minimal())
        self.assertEqual(m.minimal(),g)


@unittest.skipUnless(find_spec('sklearn'),'Demo dependencies unavailable')
class NormativeIntegrationTests(unittest.TestCase):
    def test_engine_rejects_missing_temporal_edge_in_global_model(self):
        from adaptive_explanations.scenarios.factory import make_scenario
        from adaptive_explanations.core.engine import Engine
        e,_,_=make_scenario()
        g=e.global_eum
        self.assertEqual(e.observation_model,NORMATIVE_PROFILE)
        self.assertTrue(g.is_eum())
        broken=replace(g,q=replace(g.q,attacks=g.q.attacks-{next(iter(g.dependency_edges['PEN']))}))
        with self.assertRaises(ValueError):
            Engine(broken,initial_arguments(broken),e.vocab,e.criterion,e.extract,e.claims,e.budget)

    def test_audit_and_trace_profile_distinction_and_replay(self):
        from adaptive_explanations.scenarios.factory import scripted
        from adaptive_explanations.replay.trace import export,replay_controlled_trace
        from adaptive_explanations.core.engine import audit_trace
        for mode in OBSERVATION_MODELS:
            e,d=scripted(observation_model=mode)
            self.assertTrue(audit_trace(e))
            r=json.loads(json.dumps(export(e,d)))
            self.assertEqual(r['observation_model'],mode)
            v=r['dependency_validation']
            self.assertTrue(v['profile_valid'])
            self.assertTrue(v['all_induced_states_conform'])
            self.assertEqual(v['normative_global_eum'], mode==NORMATIVE_PROFILE)
            self.assertEqual(v['required_dependencies'],list(profile_dependencies(mode)))
            self.assertTrue(replay_controlled_trace(r))
            removed=dict(r); del removed['dependency_validation']
            with self.assertRaises(ValueError): replay_controlled_trace(removed)
            # Detect falsified normative status.
            v['normative_global_eum']=not v['normative_global_eum']
            with self.assertRaises(ValueError): replay_controlled_trace(r)
        # Reconstruct the unannotated legacy baseline trace schema.
        e,d=scripted(observation_model='minimal')
        from adaptive_explanations.replay.terminology import migrate_trace
        old=migrate_trace(json.loads(json.dumps(export(e,d))),reverse=True)
        del old['trace_schema_version']; del old['dependency_validation']; del old['observation_model']
        self.assertTrue(replay_controlled_trace(old))


if __name__=='__main__': unittest.main()
