"""Versioned controlled interactive replay, separate from experimental provenance.

Reuse RecordedInputs, reconstruction and comparison from the historical verifier.
Replay the metadata profile (manifest 5) or controlled adaptive policies (6, 7).
Archived source maps are checked as a group before reconstruction.
"""
from adaptive_explanations.compatibility.sources import pinned
import argparse
import json
from pathlib import Path
from hashlib import sha256
from adaptive_explanations.replay.verification import (require, compare, canonical, RecordedInputs, reconstructed_turn,
                     ReplayError, runtime_versions, formal_source_sha256, MAX_BUDGET, TOLERANCE)
from adaptive_explanations.xai.model_metadata import PROFILE, source_sha256, make_interactive_scenario
from adaptive_explanations.core.dialogue import Agent, PROTOCOL_VERSION
from adaptive_explanations.core.engine import FrozenTransformation, Status, audit_trace
from adaptive_explanations.core.eum import OBSERVATION_MODELS
from adaptive_explanations.scenarios.factory import configure_chat, chat_rubric, chat_needs_user, make_scenario
from adaptive_explanations.strategies.controlled_adaptive import configure_adaptive_chat, POLICY, source_sha256 as adaptive_source_sha256
from adaptive_explanations.strategies.controlled_assessment import (configure_assessment_chat, interactive_assessments,
                                    POLICY as ASSESSMENT_POLICY, source_sha256 as assessment_source_sha256)
from adaptive_explanations.replay.trace import export
from adaptive_explanations.language.grounding import move_json

def replay_metadata_web(record, qbaf_backend, report):
    version = record.get('replay_manifest', {}).get('version')
    focused = version == 7
    adaptive = version in (6, 7)
    require(record.get('interface_policy') == (ASSESSMENT_POLICY if focused else POLICY if adaptive else 'conversational_v4') and record.get('trace_schema_version') == 3,
            'interface_policy', 'Unsupported controlled policy or trace schema.', 'unsupported')
    semantics = {'dfquad':'reference','qbaf_py_dfquad':'qbaf-py'}
    require(record.get('semantics') in semantics, 'semantics', 'Unsupported gradual semantics.', 'unsupported')
    original = semantics[record['semantics']]
    chosen = original if qbaf_backend == 'recorded' else qbaf_backend
    xai = record['model_metadata']['xai_backend']
    require(xai in ('exact','shap'), 'model_metadata.xai_backend', 'Unsupported XAI backend.', 'unsupported')
    report.update(recorded_qbaf_backend=original, replay_qbaf_backend=chosen, xai_backend=xai,
                  strength_comparison='exact rational' if original == chosen == 'reference' else 'absolute tolerance',
                  strength_tolerance=0 if original == chosen == 'reference' else TOLERANCE)
    manifest = record["replay_manifest"]
    metadata = manifest.get("interaction_profile") is not None
    migrated = pinned("formal", manifest.get("formal_source_sha256"), formal_source_sha256())
    if migrated:
        # Validate the whole older profile before presenting a copy to the verifier.
        manifest = {**manifest, "formal_source_sha256": formal_source_sha256()}
        if metadata or not adaptive:
            require(pinned("metadata", manifest.get("interaction_source_sha256"), source_sha256()),
                    "replay_manifest.interaction_source_sha256", "Metadata source mismatch.", "unsupported")
            manifest["interaction_source_sha256"] = source_sha256()
        if adaptive:
            strategy = assessment_source_sha256() if focused else adaptive_source_sha256()
            require(pinned("assessment" if focused else "adaptive",
                           manifest.get("adaptive_strategy_source_sha256"), strategy),
                    "replay_manifest.adaptive_strategy_source_sha256", "Strategy source mismatch.", "unsupported")
            manifest["adaptive_strategy_source_sha256"] = strategy
    if metadata or not adaptive:
        require(manifest.get("interaction_profile") == PROFILE
            and manifest.get("interaction_source_sha256") == source_sha256()
            and manifest.get("formal_source_sha256") == formal_source_sha256(),
            "replay_manifest.interaction_profile", "Interactive metadata source mismatch.", "unsupported")
    if adaptive:
        require(manifest.get("formal_source_sha256") == formal_source_sha256(),
                "replay_manifest.formal_source_sha256", "Formal source mismatch.", "unsupported")
        require(manifest.get("adaptive_strategy_source_sha256") == (assessment_source_sha256() if focused else adaptive_source_sha256()),
                "replay_manifest.adaptive_strategy_source_sha256", "Adaptive strategy source mismatch.", "unsupported")
    # Reuse the unchanged historical input-validation path after validating
    # the two additional profile fields. Do not mutate the supplied record.
    legacy_manifest = {k:v for k,v in manifest.items() if k not in {"interaction_profile", "interaction_source_sha256", "adaptive_strategy_source_sha256"}}
    events = RecordedInputs({**record, "replay_manifest": {**legacy_manifest, "version": 4}})
    events.source_compatibility = "exact_adaptive_controlled_source_match" if adaptive else "exact_interactive_metadata_source_match"
    if migrated:
        events.source_compatibility = "verified_package_layout"
    report['observation_extraction'] = 'recorded_llm' if events.llm else 'rubric'
    report['legacy_mode_inferred'] = events.legacy
    report.update(scenario_id=events.scenario_id,scenario_version=events.scenario_version,source_compatibility=events.source_compatibility)
    if not events.legacy:
        report['recorded_runtime_versions'] = record['replay_manifest']['runtime_versions']
    condition = 'manuscript' if record['condition'] == 'completeness' else record['condition']
    factory = make_interactive_scenario if metadata else make_scenario
    e, data, oracle = factory(condition, record['budget'], xai, chosen,
                                    observation_model=record['observation_model'],scenario_id=events.scenario_id,scenario_version=events.scenario_version)
    if focused:
        data = interactive_assessments(data)
        configure_assessment_chat(e, data)
    else:
        (configure_adaptive_chat if adaptive else configure_chat)(e, data)
    if events.llm:
        e.extract = FrozenTransformation(events.extractor(chat_rubric(data, oracle)))
    # Compare fixed scenario data BEFORE consuming the user or LLM evidence inputs.
    if events.manifest_version>=3:
        require(data.evidence_registry is not None, 'replay_manifest.operation_evidence','Scenario has no computed evidence registry.','unsupported')
        compare(record['replay_manifest']['operation_evidence'],data.evidence_registry.manifest(),'replay_manifest.operation_evidence')
        report['operation_evidence']='recomputed_and_matched'
    else:
        report['operation_evidence']='not_recorded_legacy'
    # Nonformal display snapshot is optional for older archives. When recorded,
    # check it against the reconstructed case rather than trusting its label.
    if 'scenario_view' in record:
        from adaptive_explanations.scenarios.view import describe_scenario
        compare(record['scenario_view'], describe_scenario(data), 'scenario_view')
        report['scenario_view'] = 'recomputed_and_matched'
    else:
        report['scenario_view'] = 'not_recorded_legacy'
    fresh = canonical(export(e, data))
    approx = original != 'reference' or chosen != 'reference'
    for key in ('condition','budget','observation_model','vocabulary','evidence_universe','model_metadata',
                'result_function','operation_mapping','dialogue_protocol','global','initial','interface_policy','trace_schema_version'):
        require(key in record, key, 'Required trace field is missing.')
        compare(record[key], fresh[key], key, approx)
    report['states_checked'] = 1
    for i, turn in enumerate(record['turns']):
        path = f'turns[{i}]'
        report['checking_move'] = i+1
        require(type(turn['t']) is int and turn['t'] == i+1, path+'.t', 'Nonconsecutive formal time.')
        require(e.outcome.status == Status.RUNNING, path, 'Recorded move follows a terminated dialogue.')
        if turn['move']['agent'] == Agent.UA.value:
            move = events.user(e, data, turn, i)
            e.advance_user(move)
        elif turn['move']['agent'] == Agent.XA.value:
            require(not chat_needs_user(e), path, 'Explainer move at a scheduled user turn.')
            move = e.advance_explainer()
            require(move is not None, path+'.move', 'Strategy is undefined at this prefix.')
            compare(turn['move'], move_json(move), path+'.move')
        else:
            raise ReplayError(path+'.move.agent','Unknown formal agent.')
        # Fail at the first differing state, without consuming later recorded inputs.
        rebuilt = reconstructed_turn(e,i,move)
        compare(turn, rebuilt, path, approx)
        report['moves_checked'] = i+1
        report['states_checked'] = i+2
    require(not events.commits, 'grounding_records', 'Extra committed user input without a formal move.')
    # HTTP commits complete all automatic explainer moves before the trace is exposed.
    if e.outcome.status == Status.RUNNING and not chat_needs_user(e):
        require(record['outcome']['status'] == Status.UNDEFINED_STRATEGY.value, 'outcome', 'Trace stops during an automatic explainer turn.')
        require(e.advance_explainer() is None, 'outcome','Strategy is not undefined.')
    events.check_attempts(e,data)
    require(events.checked_proposal_attempts == {i for i,r in enumerate(events.api) if 'index' in r['output']},
            'grounding_records', 'Proposal attempt does not correspond to any reconstructed user turn.')
    if events.abort_requested:
        require(e.outcome.status == Status.RUNNING and chat_needs_user(e), 'outcome', 'Abort requested after termination or during automatic explainer turn.')
        e.abort()
    require(audit_trace(e), 'audit', 'Independent formal invariant audit failed.')
    final = canonical(export(e, data))
    compare(record['outcome'], final['outcome'], 'outcome')
    compare(record['dependency_validation'], final['dependency_validation'], 'dependency_validation')
    report.update(events.unused_summary(), outcome=final['outcome'], states_checked=len(e.gamma.states),
                  formal_audit=True, checking_move=None)
    report['checks'] = ['Fixed scenario, vocabulary and result function','Initial EUM and all per-move EUMs, base scores and strengths',
                        'Committed choices, accepted proposal provenance and observation rubric',
                        'Formal protocol, scheduler, deterministic strategy selection and maximality',
                        'Observations, logical evidence, claims, dependency conformance and final outcome']
    # UI feedback is not a formal move or an input to the framework.
    report['scope_note'] = ('Checks the registered demonstrator and recorded accepted LLM outputs, not the semantic correctness of raw text, '
                            'the authenticity of the file, uncommitted API attempts, or nonformal interface feedback. '
                            'A verified trace can have a failed or incomplete dialogue outcome. ' 
                            'For a pinned compatibility replay, the implementation is refactored, not byte-identical to the original source.')


def verify_metadata_trace(record, qbaf_backend='recorded'):
    """Offline replay of the metadata profile or shared adaptive controlled policy."""
    report = {'verified':False,'status':'mismatch','moves_checked':0,'states_checked':0,
              'offline':True,'api_calls_made':0,'formal_audit':False}
    try:
        require(__debug__, 'runtime', 'Run without Python -O; the formal audit uses assertions.', 'unsupported')
        require(qbaf_backend in ('recorded','reference','qbaf-py'), 'qbaf_backend', 'Unknown replay backend.', 'unsupported')
        require(isinstance(record, dict), 'trace', 'Expected a JSON trace object.')
        report['trace_sha256'] = sha256(json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        report['replay_runtime_versions'] = runtime_versions()
        report['formal_source_sha256'] = formal_source_sha256()
        require(type(record.get('budget')) is int and 1 <= record['budget'] <= MAX_BUDGET,
                'budget', f'Verifier supports budgets 1–{MAX_BUDGET}.', 'unsupported')
        require(isinstance(record.get('turns'),list) and len(record['turns']) <= record['budget'], 'turns', 'Invalid move sequence.')
        require(isinstance(record.get('grounding_records'),list), 'grounding_records', 'Missing grounding record list.')
        require(record.get('dialogue_protocol') == PROTOCOL_VERSION, 'dialogue_protocol',
                'Trace uses a different dialogue protocol; replay with its original project version.', 'unsupported')
        manifest = record.get('replay_manifest')
        require(isinstance(manifest,dict) and type(manifest.get('version')) is int
                and manifest['version'] in (5, 6, 7) and record.get('trace_schema_version') == 3,
                'replay_manifest','Expected controlled metadata or adaptive manifest (5, 6 or 7).','unsupported')
        report['terminology_migration'] = False
        require(record.get('observation_model') in OBSERVATION_MODELS, 'observation_model',
                'Unknown EUM dependency profile.', 'unsupported')
        replay_metadata_web(record, qbaf_backend, report)
        report['trace_kind'] = 'web'
        report.update(verified=True,status='verified',message='Formal execution reproduced; recorded states and outcome agree.')
    except ReplayError as exc:
        report.update(status=exc.status, mismatch_path=exc.path, message=str(exc))
    except ImportError as exc:
        report.update(status='unavailable',message=f'Required local dependency is unavailable: {exc.name or type(exc).__name__}. No fallback used.')
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, AssertionError, OverflowError) as exc:
        report.update(message=f'Invalid trace or formal replay/audit failure ({type(exc).__name__}).', mismatch_path='trace')
    except (RuntimeError, OSError) as exc:
        report.update(status='error', message=f'Local replay runtime failure ({type(exc).__name__}); no fallback used.')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('--qbaf-backend',choices=['recorded','reference','qbaf-py'],default='recorded')
    p.add_argument('--report',type=Path)
    a = p.parse_args()
    with a.trace.open(encoding='utf-8') as f:
        report = verify_metadata_trace(json.load(f), a.qbaf_backend)
    text = json.dumps(report,indent=2,ensure_ascii=False)
    print(text)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(text+'\n',encoding='utf-8')
    return 0 if report['verified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
