"""Offline conformance replay for registered, versioned demonstrator scenarios.

Inputs: scenario configuration, committed user choices, and recorded LLM outputs.
Outputs: a reconstructed execution and a comparison with the saved formal states.
No network, live sessions, or OpenAI client is used. This is not a signature check
or a test of the semantic accuracy of an LLM's interpretation of natural language.
"""
from adaptive_explanations.compatibility.sources import pinned
from adaptive_explanations.compatibility.sources import source_path
from fractions import Fraction
import argparse
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import platform
import json
from pathlib import Path
from math import isclose

from adaptive_explanations.core.dialogue import Agent, Kind, PROTOCOL_VERSION
from adaptive_explanations.core.engine import FrozenTransformation, Status, audit_trace
from adaptive_explanations.core.eum import Observation, ObservationType, OBSERVATION_MODELS
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.scenarios.factory import (make_scenario, configure_chat, chat_needs_user,
                       chat_user_options, chat_rubric)
from adaptive_explanations.replay.trace import export, replay_controlled_trace
from adaptive_explanations.scenarios.registry import available_scenarios, DEFAULT_SCENARIO, DEFAULT_VERSION
from adaptive_explanations.replay.replay_compat import STEP1_SOURCE_SHA256, STEP2A_SOURCE_SHA256, STEP2B_SOURCE_SHA256, STEP2C_SOURCE_SHA256, POS_NEG_SOURCE_SHA256, IRIS_CONFIRMATION_SOURCE_SHA256
from adaptive_explanations.replay.terminology import migrate_trace
from adaptive_explanations.replay.replay_compat import granular_formal_compatibility, evidence_formal_compatibility, scenario_existed_at

TOLERANCE = 1e-10
MAX_BUDGET = 128  # Resource limit of this verifier; not a formal protocol constraint.
FORMAL_MODULES = ('eum.py','dialogue.py','engine.py','logic.py','criteria.py','scenario.py','xai.py','language.py',
                  'prediction.py','scenario_spec.py','scenario_registry.py','scenarios/__init__.py','scenarios/synthetic_machine.py',
                  'operations.py','xai_operations.py','evidence.py','scenarios/iris_classification.py','scenarios/iris_confirmation.py','scenarios/iris_granular.py','scenarios/iris_enriched.py')


def formal_source_sha256():
    # Normalize line endings for Windows/POSIX installations of the same source.
    source = {name:sha256(source_path(name).read_text(encoding='utf-8').encode()).hexdigest() for name in FORMAL_MODULES}
    return source


def runtime_versions():
    result = {'python':platform.python_version()}
    for package in ('scikit-learn','numpy','shap','QBAF-Py','pydantic','openai'):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


class ReplayError(ValueError):
    def __init__(self, path, message, status='mismatch'):
        super().__init__(message)
        self.path, self.status = path, status


def require(condition, path, message, status='mismatch'):
    if not condition:
        raise ReplayError(path, message, status)


def canonical(value):
    """Normalize tuples as JSON arrays; reject non-JSON numeric values."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def compare(expected, actual, path, approximate_strengths=False):
    """Strict structural comparison; only QBAF-Py-derived strengths may be approximate."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        require(expected.keys() == actual.keys(), path, 'Field or argument keys differ.')
        for k in expected:
            compare(expected[k], actual[k], f'{path}.{k}', approximate_strengths)
    elif isinstance(expected, list) and isinstance(actual, list):
        require(len(expected) == len(actual), path, 'Sequence lengths differ.')
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, f'{path}[{i}]', approximate_strengths)
    elif path.split('.')[-2:-1] == ['strengths'] and isinstance(expected, str) and isinstance(actual, str):
        try:
            a, b = Fraction(expected), Fraction(actual)
        except (ValueError, ZeroDivisionError) as exc:
            raise ReplayError(path, 'Invalid numeric strength.') from exc
        require(0 <= a <= 1 and 0 <= b <= 1, path, 'Strength outside [0,1].')
        require(a == b or (approximate_strengths and isclose(float(a), float(b), abs_tol=TOLERANCE, rel_tol=0)),
                path, 'Recomputed strength differs from the recorded strength.')
    else:
        require(type(expected) is type(actual) and expected == actual, path, 'Reconstructed value differs.')


class RecordedInputs:
    """Validate API payloads against independently reconstructed menus and rubrics.

    New traces link a committed move to response indices. Older web traces contain
    the two ordered streams but not the links or extraction mode; use the last
    corresponding call at the exact prefix. Never use saved EUMs as replay inputs.
    Discarded proposals and failed attempts are not a complete HTTP event journal.
    """
    def __init__(self, record):
        self.api, self.commits = [], []
        self.used = set()
        for item in record['grounding_records']:
            require(isinstance(item, dict), 'grounding_records', 'Invalid record entry.')
            if 'input' in item and 'output' in item:
                require(not self.commits, 'grounding_records', 'API records must precede committed choices.')
                require(isinstance(item['input'], dict) and isinstance(item['input'].get('history'), list)
                        and isinstance(item['output'], dict), 'grounding_records', 'Invalid API record.')
                require(isinstance(item.get('model'), str) and bool(item['model']), 'grounding_records', 'Missing recorded model ID.')
                p, o = item['input'], item['output']
                require((set(p) == {'history','options','user_text'} and set(o) == {'index','reason'})
                        or (set(p) == {'history','rubric_allowed_observations'} and set(o) == {'observations'}),
                        'grounding_records', 'Unrecognized API transformation record.')
                self.api.append(item)
            elif 'revision' in item:
                self.commits.append(item)
            else:
                raise ReplayError('grounding_records', 'Unrecognized record entry.')
        manifest = record.get('replay_manifest')
        self.legacy = manifest is None
        self.llm = any('observations' in x['output'] for x in self.api)
        self.nl_enabled = bool(self.api)
        # Schema-1 recordings did not contain a scenario version; they are
        # precisely the old synthetic-machine instantiation. Do not waive hashes
        # for arbitrary source changes: allow only the pinned, tested refactor.
        self.scenario_id = DEFAULT_SCENARIO
        self.scenario_version = DEFAULT_VERSION
        self.source_compatibility = 'legacy_unrecorded'
        self.manifest_version = 0
        if not self.legacy:
            require(isinstance(manifest,dict) and type(manifest.get('version')) is int and manifest['version'] in (1,2,3,4),
                    'replay_manifest','Unsupported replay manifest.','unsupported')
            keys = {'version','scenario','natural_language_enabled','observation_extraction','abort_requested','formal_source_sha256','runtime_versions'}
            self.manifest_version=manifest['version']
            if self.manifest_version >= 2:
                keys.add('scenario_version')
            if self.manifest_version >= 3:
                keys.add('operation_evidence')
            require(set(manifest) == keys
                    and isinstance(manifest['scenario'],str)
                    and type(manifest['natural_language_enabled']) is bool
                    and type(manifest['abort_requested']) is bool
                    and manifest['observation_extraction'] in {'rubric','recorded_llm'}, 'replay_manifest', 'Invalid replay manifest.')
            self.scenario_id = manifest['scenario']
            self.scenario_version = manifest.get('scenario_version',DEFAULT_VERSION)
            require(type(self.scenario_version) is int and (self.scenario_id,self.scenario_version) in
                    {(r.id,r.version) for r in available_scenarios()},
                    'replay_manifest.scenario_version','Unregistered scenario or unsupported version.','unsupported')
            current_source = formal_source_sha256()
            if self.manifest_version == 4:
                if manifest['formal_source_sha256']==current_source:
                    self.source_compatibility='exact_source_match'
                elif pinned("formal", manifest["formal_source_sha256"], current_source):
                    self.source_compatibility = "verified_package_layout"
                elif (self.scenario_id,self.scenario_version) in ((DEFAULT_SCENARIO,1),('iris_classification',1),('iris_classification',2)) and granular_formal_compatibility(manifest['formal_source_sha256'],current_source):
                    self.source_compatibility='verified_granular_scenario_registration'
                elif evidence_formal_compatibility(manifest['formal_source_sha256'],current_source):
                    require(scenario_existed_at(manifest['formal_source_sha256'],(self.scenario_id,self.scenario_version)),
                            'replay_manifest.scenario_version','Recorded source predates the scenario.','unsupported')
                    self.source_compatibility='verified_evidence_acquisition_registration'
                else:
                    require(manifest['formal_source_sha256']==POS_NEG_SOURCE_SHA256
                            and current_source==IRIS_CONFIRMATION_SOURCE_SHA256
                            and (self.scenario_id,self.scenario_version) in ((DEFAULT_SCENARIO,1),('iris_classification',1)),
                            'replay_manifest.formal_source_sha256','Source does not match a pinned compatible implementation.','unsupported')
                    self.source_compatibility='verified_iris_confirmation_refactor'
            else:
                candidates = {1: ((STEP1_SOURCE_SHA256,'step1'),),
                              2: ((STEP2A_SOURCE_SHA256,'step2a'),),
                              3: ((STEP2B_SOURCE_SHA256,'step2b'),(STEP2C_SOURCE_SHA256,'step2c'))}
                stage = next((name for fingerprint,name in candidates[self.manifest_version]
                              if manifest['formal_source_sha256']==fingerprint),None)
                require(stage is not None and current_source==IRIS_CONFIRMATION_SOURCE_SHA256
                        and ((stage=='step2c' and (self.scenario_id,self.scenario_version) in ((DEFAULT_SCENARIO,1),('iris_classification',1))) or (self.scenario_id,self.scenario_version)==(DEFAULT_SCENARIO,DEFAULT_VERSION)),
                        'replay_manifest.formal_source_sha256','Source is not a pinned terminology compatibility pair. Use the original implementation.','unsupported')
                self.source_compatibility=f'verified_terminology_migration_{stage}'
            require(isinstance(manifest['runtime_versions'],dict), 'replay_manifest.runtime_versions', 'Invalid recorded runtime metadata.')
            self.llm = manifest['observation_extraction'] == 'recorded_llm'
            self.nl_enabled = manifest['natural_language_enabled']
            require(self.nl_enabled or not (self.llm or self.api), 'replay_manifest', 'API records/LLM extraction inconsistent with opt-in.')
            require(self.llm or not any('observations' in x['output'] for x in self.api),
                    'replay_manifest', 'Recorded LLM observations inconsistent with extraction mode.')
        self.current = None
        self.count_proposals = 0
        self.count_extractions = 0
        self.checked_proposal_attempts = set()
        self.abort_requested = record["outcome"]["status"] == "aborted" if self.legacy else manifest["abort_requested"]
        self.last_index = -1

    def take(self, field, history, output_key, path):
        candidates = [i for i,r in enumerate(self.api) if output_key in r['output'] and r['input']['history'] == history]
        if self.legacy:
            require(bool(candidates), path, 'Missing recorded API result for the exact dialogue prefix.')
            i = candidates[-1]
        else:
            i = self.current.get(field)
            require(type(i) is int and i in candidates, path, 'Missing or invalid committed API response link.')
            require(i == candidates[-1], path, 'Response link does not identify the last corresponding call.')
        require(i not in self.used and i > self.last_index, path, 'Committed API response order or reuse is invalid.')
        self.last_index = i
        self.used.add(i)
        return self.api[i]

    def check_attempts(self, e, data):
        """All proposal calls (including unused/abstained ones) must have used a real menu.

        Observation attempts on uncommitted prefixes are not re-executed; the
        original log does not include every failed HTTP or external API call.
        """
        if not chat_needs_user(e):
            return
        history = [move_json(m) for m in e.state.D]
        options = [move_json(m) for m in chat_user_options(e,data)]
        for i,r in enumerate(self.api):
            if 'index' not in r['output'] or r['input']['history'] != history:
                continue
            path = f'grounding_records[{i}]'
            compare(options,r['input']['options'],path+'.input.options')
            raw, out = r['input']['user_text'], r['output']
            require(isinstance(raw,str) and 0<len(raw)<=2000 and type(out['index']) is int
                    and isinstance(out['reason'],str), path, 'Invalid recorded proposal attempt.')
            # Out-of-range proposals may legitimately have been rejected. Never actuate them.
            self.checked_proposal_attempts.add(i)

    def user(self, e, data, turn, index):
        path = f'turns[{index}].move'
        require(index < e.budget and chat_needs_user(e), path, 'Recorded user move is not at a scheduled user turn.')
        require(bool(self.commits), path, 'Missing committed user input log.')
        c = self.commits.pop(0)
        self.current = c
        require(type(c.get('revision')) is int and c['revision'] == index, path, 'Commit revision differs.')
        compare(turn['move'], c.get('chosen'), path+'.committed_choice')
        self.check_attempts(e,data)
        options = chat_user_options(e, data)
        matches = [m for m in options if move_json(m) == c['chosen']]
        require(len(matches) == 1, path, 'Committed choice is not in the reconstructed legal menu.')
        mode = c.get('input_mode')
        require(mode in ('option','confirmed_interpretation','natural_language_send'), path, 'Unknown input mode.')
        if not self.legacy:
            require(set(c) == {'revision','chosen','input_mode','raw','proposal_record','observation_record'}, path, 'Invalid commitment record.')
            require(self.llm or c['observation_record'] is None, path, 'Unexpected LLM observation link.')
        if mode == 'option':
            require(c.get('raw') is None and c.get('proposal_record') is None, path, 'Option carries unexpected natural-language provenance.')
        else:
            require(self.nl_enabled and isinstance(c.get('raw'), str) and 0 < len(c['raw']) <= 2000,
                    path, 'Missing or invalid natural-language input.')
            history = [move_json(m) for m in e.state.D]
            r = self.take('proposal_record', history, 'index', path+'.grounding')
            compare({'history':history,'options':[move_json(m) for m in options],'user_text':c['raw']},
                    r['input'], path+'.grounding.input')
            out = r['output']
            i = out['index']
            require(type(i) is int and 0 <= i < len(options) and isinstance(out['reason'], str), path+'.grounding.output', 'Invalid or abstained proposal cannot be committed.')
            require(options[i] == matches[0], path+'.grounding.output', 'Recorded proposal selects a different move.')
            self.count_proposals += 1
        return matches[0]

    def extractor(self, rubric):
        def extract(D):
            if not D or D[-1].agent != Agent.UA:
                return frozenset()
            history = [move_json(m) for m in D]
            path = f'turns[{len(D)-1}].observation_extraction'
            r = self.take('observation_record', history, 'observations', path)
            allowed = frozenset(rubric(D))
            payload = {'history':history, 'rubric_allowed_observations':[{'kind':o.kind.value,'topic':o.topic} for o in sorted(allowed)]}
            compare(payload, r['input'], path+'.input')
            output = r['output']['observations']
            require(isinstance(output, list), path+'.output', 'Invalid observation list.')
            items = []
            for x in output:
                require(isinstance(x, dict) and set(x) == {'kind','topic'} and isinstance(x['kind'],str)
                        and isinstance(x['topic'],str), path+'.output', 'Invalid observation item.')
                try:
                    items.append(Observation(ObservationType(x['kind']),x['topic'],len(D)))
                except ValueError as exc:
                    raise ReplayError(path+'.output', 'Unknown observation type.') from exc
            result = frozenset(items)
            require(result <= allowed, path+'.output', 'Recorded extraction is not warranted by the rubric.')
            self.count_extractions += 1
            return result
        return extract

    def unused_summary(self):
        unused = [r for i,r in enumerate(self.api) if i not in self.used]
        return {'recorded_api_calls':len(self.api), 'committed_proposals_checked':self.count_proposals,
                'observation_extractions_checked':self.count_extractions,
                'uncommitted_or_unused_api_records':len(unused),
                'proposal_attempts_checked':len(self.checked_proposal_attempts),
                'recorded_move_abstentions':sum(type(r['output'].get('index')) is int and r['output']['index']==-1 for r in unused)}


def reconstructed_turn(e, i, move):
    """Build the snapshot from the newly reached state, not from saved values."""
    previous, state = e.gamma.states[-2:]
    q = state.M.q
    decision = None
    if move.agent == Agent.XA:
        eligible = e.strategy.eligible_moves(previous)
        maximal = e.strategy.maximal(previous, eligible)
        decision = {'eligible_count':len(eligible),'maximal_count':len(maximal),'selected_maximal':move in maximal}
    return canonical({'t':i+1, 'move':move_json(move), 'strategy_decision':decision,
        'observations':[{'kind':o.kind.value,'topic':o.topic,'time':o.time} for o in sorted(e.gamma.observations[-1])],
        'claims':sorted(map(str,e.claims(state.D))) if move.kind == Kind.PRESENT else [],
        'active':sorted(q.arguments), 'attacks':sorted(q.attacks), 'supports':sorted(q.supports),
        'base':{a:str(v) for a,v in sorted(q.base.items())},
        'strengths':{a:str(v) for a,v in sorted(e.semantics(q).items())}, 'evidence':sorted(map(str,state.K))})


def replay_web(record, qbaf_backend, report):
    require(record.get('interface_policy') == 'conversational_v4' and record.get('trace_schema_version') == 3,
            'interface_policy', 'Only the current conversational_v4 web trace schema is supported.', 'unsupported')
    semantics = {'dfquad':'reference','qbaf_py_dfquad':'qbaf-py'}
    require(record.get('semantics') in semantics, 'semantics', 'Unsupported gradual semantics.', 'unsupported')
    original = semantics[record['semantics']]
    chosen = original if qbaf_backend == 'recorded' else qbaf_backend
    xai = record['model_metadata']['xai_backend']
    require(xai in ('exact','shap'), 'model_metadata.xai_backend', 'Unsupported XAI backend.', 'unsupported')
    report.update(recorded_qbaf_backend=original, replay_qbaf_backend=chosen, xai_backend=xai,
                  strength_comparison='exact rational' if original == chosen == 'reference' else 'absolute tolerance',
                  strength_tolerance=0 if original == chosen == 'reference' else TOLERANCE)
    events = RecordedInputs(record)
    report['observation_extraction'] = 'recorded_llm' if events.llm else 'rubric'
    report['legacy_mode_inferred'] = events.legacy
    report.update(scenario_id=events.scenario_id,scenario_version=events.scenario_version,source_compatibility=events.source_compatibility)
    if not events.legacy:
        report['recorded_runtime_versions'] = record['replay_manifest']['runtime_versions']
    condition = 'manuscript' if record['condition'] == 'completeness' else record['condition']
    e, data, oracle = make_scenario(condition, record['budget'], xai, chosen,
                                    observation_model=record['observation_model'],scenario_id=events.scenario_id,scenario_version=events.scenario_version)
    configure_chat(e, data)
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


def verify_trace(record, qbaf_backend='recorded'):
    """Return a JSON-serializable conformance report; fail closed on invalid input.

    For web traces use a fresh local engine with recorded API outputs. Controlled
    traces retain the original exact replay method and recorded backend. Cross-
    backend comparisons apply a 1e-10 absolute tolerance only to argument strengths.
    """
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
        schema = record.get('trace_schema_version')
        manifest = record.get('replay_manifest')
        if manifest is not None:
            require(isinstance(manifest,dict) and type(manifest.get('version')) is int
                    and ((manifest['version'] in (1,2,3) and schema==2)
                         or (manifest['version']==4 and schema==3)),
                    'replay_manifest','Inconsistent terminology and manifest versions.','unsupported')
        report['terminology_migration'] = schema in (None,2)
        if schema == 2 or (schema is None and record.get('interface_policy') is not None):
            record = migrate_trace(record)
        if record.get('interface_policy') is not None:
            require(record.get('observation_model') in OBSERVATION_MODELS, 'observation_model', 'Unknown EUM dependency profile.', 'unsupported')
            replay_web(record, qbaf_backend, report)
            report['trace_kind'] = 'web'
        else:
            require(qbaf_backend == 'recorded', 'qbaf_backend', 'For controlled traces use the original recorded backend.', 'unsupported')
            require(not record['grounding_records'], 'grounding_records', 'LLM traces without a supported interface policy cannot be verified.', 'unsupported')
            require(record.get('semantics') in ('dfquad','qbaf_py_dfquad'), 'semantics', 'Unsupported gradual semantics.', 'unsupported')
            require(replay_controlled_trace(record), 'trace', 'Controlled trace replay failed.')
            report.update(trace_kind='controlled', moves_checked=len(record['turns']), states_checked=len(record['turns'])+1,
                          formal_audit=True,outcome=record['outcome'],replay_qbaf_backend=record['semantics'],
                          scope_note='Exact controlled-trace replay with the recorded backend; not evidence of human comprehension.')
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
        report = verify_trace(json.load(f), a.qbaf_backend)
    text = json.dumps(report,indent=2,ensure_ascii=False)
    print(text)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(text+'\n',encoding='utf-8')
    return 0 if report['verified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
