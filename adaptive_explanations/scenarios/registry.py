"""Explicit versioned registry of reproducible scenario factories.

Adding a scenario means registering a trusted factory in this module and testing
its specification. A trace cannot name an arbitrary import or executable file.
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable
from adaptive_explanations.scenarios.specification import ScenarioSpec
from adaptive_explanations.scenarios.synthetic_machine import make_spec as synthetic_spec
from adaptive_explanations.scenarios.iris_classification import make_spec as iris_spec
from adaptive_explanations.scenarios.iris_confirmation import make_spec as iris_confirmation_spec
from adaptive_explanations.scenarios.iris_granular import make_spec as iris_granular_spec
from adaptive_explanations.scenarios.iris_enriched import make_spec as iris_enriched_spec


@dataclass(frozen=True)
class ScenarioRegistration:
    id: str
    version: int
    label: str
    factory: Callable[[str],ScenarioSpec]


_REGISTRY = MappingProxyType({
    ('iris_classification',1):ScenarioRegistration('iris_classification',1,'Iris species classification',iris_spec),
    ('iris_classification',2):ScenarioRegistration('iris_classification',2,'Iris species classification',iris_confirmation_spec),
    ('iris_granular',1):ScenarioRegistration('iris_granular',1,'Iris species classification — granular topics',iris_granular_spec),
    ('iris_granular_enriched',1):ScenarioRegistration('iris_granular_enriched',1,'Iris species classification — expanded assessments',iris_enriched_spec),
    ('synthetic_machine',1):ScenarioRegistration('synthetic_machine',1,'Machine-inspection prediction',synthetic_spec),
})
DEFAULT_SCENARIO = 'synthetic_machine'
DEFAULT_VERSION = 1


def available_scenarios():
    """Return deterministic, versioned entries; does not instantiate any model."""
    return tuple(_REGISTRY[k] for k in sorted(_REGISTRY))


def load_scenario(scenario_id=DEFAULT_SCENARIO, *, version=None, backend='exact'):
    if not isinstance(scenario_id,str) or (version is not None and type(version) is not int):
        raise ValueError('Invalid scenario identity or version.')
    versions = [v for i,v in _REGISTRY if i == scenario_id]
    if not versions:
        raise ValueError(f'Unregistered scenario: {scenario_id}')
    # Default to the current registered version; replay always supplies the recorded version.
    selected = max(versions) if version is None else version
    registration = _REGISTRY.get((scenario_id,selected))
    if registration is None:
        raise ValueError(f'Unsupported scenario version: {scenario_id}@{selected}')
    spec = registration.factory(backend)
    if not isinstance(spec,ScenarioSpec) or (spec.scenario_id,spec.version) != (scenario_id,selected):
        raise ValueError('Registered factory returned an inconsistent scenario identity.')
    return spec
