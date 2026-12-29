"""Pinned compatibility for the experiment launcher's path-only revision.

This table cannot authorize arbitrary future runner changes. Other formal,
experiment-source and runtime fingerprints must be identical; old records
are still fully reexecuted by the caller, with no change to stored provenance.
"""
from adaptive_explanations.compatibility.sources import study_transition
from copy import deepcopy
from adaptive_explanations.replay.replay_compat import granular_experiment_compatibility, evidence_experiment_compatibility, PRE_GRANULAR_SOURCES

PREVIOUS_RUNNER = "7536fd8a4648a1c34554e1ec3ea22b64ab9ff739b728b48efbb89f9ae348c517"
RENAMED_RUNNER = "ba7c315aede30a5df6de60a373f8061b157f005e190e069f653f2a3556d9a7a7"


def source_compatibility(recorded, current):
    if recorded == current:
        return "exact"
    if study_transition("experiment", recorded, current):
        return "verified_package_layout"
    if evidence_experiment_compatibility(recorded,current):
        return ("verified_granular_scenario_registration" if recorded["formal_source_sha256"] == PRE_GRANULAR_SOURCES["formal_source_sha256"] else "verified_evidence_acquisition_registration")
    if granular_experiment_compatibility(recorded,current):
        return "verified_granular_scenario_registration"
    if isinstance(recorded, dict):
        old_sources = recorded.get("experiment_source_sha256")
        new_sources = current.get("experiment_source_sha256")
        if (isinstance(old_sources, dict) and isinstance(new_sources, dict)
                and old_sources.get("experiment_runner.py") == PREVIOUS_RUNNER
                and new_sources.get("experiment_runner.py") == RENAMED_RUNNER
                and "experiment_replay_compat.py" not in old_sources
                and "experiment_replay_compat.py" in new_sources):
            expected = deepcopy(current)
            expected["experiment_source_sha256"]["experiment_runner.py"] = PREVIOUS_RUNNER
            del expected["experiment_source_sha256"]["experiment_replay_compat.py"]
            if recorded == expected:
                return "verified_launcher_path_rename"
    raise ValueError("Experiment source or runtime differs; use the recorded environment.")
