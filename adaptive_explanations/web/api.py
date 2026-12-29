"""Local research chat. The formal engine is the sole authority for transitions.
Two input paths: explicit option selection, or user-authorized interpretation of
natural language into one canonical move. Raw text remains an interface log.
"""
from dataclasses import dataclass, field
from threading import RLock
from uuid import uuid4
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr
from adaptive_explanations.scenarios.factory import (make_scenario, configure_chat, advance_chat_until_user,
                       chat_user_options, chat_needs_user, chat_rubric, chat_remedies)
from adaptive_explanations.core.engine import Status, FrozenTransformation
from adaptive_explanations.language.grounding import OpenAIGrounding, GroundingError, move_json
from adaptive_explanations.language.policies import BY_NAME, factory_for
from adaptive_explanations.core.dialogue import Kind, Agent
from adaptive_explanations.core.eum import Observation, ObservationType
from math import prod
from adaptive_explanations.replay.trace import export
from adaptive_explanations.scenarios.view import catalog_for, describe_scenario


class Start(BaseModel):
    model_config = ConfigDict(extra='forbid')
    condition: str = 'full'
    observation_model: str = 'pen_nep'
    use_openai: bool = False
    llm_observations: bool = False
    natural_conversation: bool = False
    natural_policy_version: int = 12
    controlled_policy_version: int = 4
    interactive_metadata: bool = False
    scenario_id: StrictStr | None = None
    scenario_version: StrictInt | None = None


class Submit(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int
    index: int
    confirm: bool = False


class Interpret(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int
    text: str


@dataclass
class Session:
    engine: object
    data: object
    grounding: object = None
    scenario_view: dict = field(default_factory=dict)
    lock: object = field(default_factory=RLock)
    records: list = field(default_factory=list)
    raw_by_turn: dict = field(default_factory=dict)
    pending: dict | None = None
    feedback: list = field(default_factory=list)
    llm_observations: bool = False
    abort_requested: bool = False
    natural: object = None


def guard_feedback_extraction(extract):
    """Enforce the manuscript's mutually exclusive feedback constraint for
    interactive sessions, including custom extractors. The original shared
    engine and its archived experiment-source fingerprints stay unchanged."""
    def checked(D):
        result = frozenset(extract(D))
        pos = {(o.topic, o.time) for o in result if isinstance(o, Observation) and o.kind == ObservationType.POSITIVE}
        neg = {(o.topic, o.time) for o in result if isinstance(o, Observation) and o.kind == ObservationType.NEGATIVE}
        if pos & neg:
            raise ValueError("Positive and negative observations are mutually exclusive at a topic and time")
        return result
    return FrozenTransformation(checked)


def label(move, data):
    topic = data.topic_labels.get(move.topic, move.topic)
    if move.kind == Kind.OPEN:
        return f'Open topic: {topic}'
    if move.kind == Kind.CLOSE:
        return f'Close topic: {topic}'
    if move.kind == Kind.COMPUTE:
        return f'Compute {move.operation.replace("_", " ")}'
    return move.utterance


def option_label(move, data):
    topic = data.topic_labels.get(move.topic, move.topic)
    if move.kind == Kind.ASK:
        return f'Explain more about {topic.lower()}'
    return label(move, data)


def create_app(model=None, client=None, scenario_factory=make_scenario):
    app = FastAPI(title='Adaptive explanation — conversational research interface')
    sessions = {}
    registry_lock = RLock()
    model = model or os.getenv('OPENAI_MODEL')
    catalog, default_scenario = catalog_for(scenario_factory)
    allowed_scenarios = {(item['id'], item['version']) for item in catalog_for(scenario_factory, include_historical=True)[0]}

    def get(sid):
        with registry_lock:
            if sid not in sessions:
                raise HTTPException(404, 'Unknown session')
            return sessions[sid]

    def revision(s):
        return len(s.engine.state.D)

    def current_options(s):
        if s.natural is not None:
            return s.natural.options()
        return chat_user_options(s.engine, s.data) if chat_needs_user(s.engine) else ()

    def state(s):
        e, data = s.engine, s.data
        options = current_options(s)
        messages = []
        remedies = set(chat_remedies(data).values())
        seen_checks = set()
        def routing_messages(at):
            for x in getattr(s.natural, 'routing_exchanges', ()):
                if x['revision'] == at:
                    background = x['disposition'] == 'background'
                    source = ('model_metadata' if background else 'topic_guidance'
                              if x['disposition'] == 'guidance' else 'topic_routing')
                    messages.extend([
                        {'agent': 'ua', 'kind': 'metadata_request' if background else 'clarification_input',
                         'text': x['raw'], 't': at, 'formal': False, 'source': source},
                        {'agent': 'interface', 'kind': 'metadata_response' if background else 'routing_clarification',
                         'text': x['reply'], 't': at, 'formal': False, 'source': source},
                    ])
        routing_messages(0)
        for i, m in enumerate(e.state.D, 1):
            if m.kind == Kind.COMPUTE:
                continue  # Internal move is preserved in the formal trace.
            canonical = label(m, data)
            if m.agent == Agent.XA and m.kind == Kind.CLOSE:
                canonical = f'We can close the {data.topic_labels[m.topic].lower()} topic.'
            raw = s.raw_by_turn.get(i)
            check_key = (m.topic,m.utterance)
            reassessment = m.kind == Kind.CHECK and check_key in seen_checks
            if m.kind == Kind.CHECK: seen_checks.add(check_key)
            corrective = m.kind == Kind.PRESENT and m.utterance in remedies
            if s.natural is not None and m.kind == Kind.PRESENT and i > 1:
                corrective = any(o.kind == ObservationType.NEGATIVE and o.topic == m.topic
                                 for o in e.gamma.observations[i-2])
            messages.append({'agent': m.agent.value, 'kind': m.kind.value,
                             'topic': m.topic, 'topic_label': data.topic_labels.get(m.topic),
                             'text': raw if raw is not None else canonical,
                             'canonical': canonical, 't': i, 'formal': True,
                             'reassessment': reassessment, 'corrective': corrective})
            messages.extend(f for f in s.feedback if f['t'] == i)
            routing_messages(i)
        guidance = ''
        if e.outcome.status == Status.RUNNING:
            if not e.state.D:
                guidance = 'Ask about the prediction, or choose a topic to begin.'
            elif e.state.D[-1].kind == Kind.CHECK:
                guidance = 'Answer the check, ask a follow-up, or open another topic.'
            elif e.state.D[-1].kind == Kind.CLARIFY:
                guidance = 'Choose another topic, ask a follow-up, or share what you understand.'
        return {'revision': revision(s), 'status': e.outcome.status.value,
                'scenario_view': s.scenario_view,
                'messages': messages, 'guidance': guidance,
                'options': [{'index': i, 'label': option_label(m, data),
                             'kind': m.kind.value, 'topic': m.topic}
                            for i, m in enumerate(options)],
                'openai': s.grounding is not None, 'natural_conversation': s.natural is not None, 'budget': e.budget,
                'formal_moves': len(e.state.D), 'interface_policy': e.chat_policy, 'observation_model': e.observation_model,
                'normative_global_eum': e.global_eum.is_eum(),
                'profile_valid': e.global_eum.conforms_to_profile()}

    def check(s, rev):
        if rev != revision(s):
            raise HTTPException(409, 'Stale revision; refresh state')
        if s.engine.outcome.status != Status.RUNNING or not chat_needs_user(s.engine):
            raise HTTPException(409, 'No user turn pending')

    def propose(s, body):
        check(s, body.revision)
        if not s.grounding:
            raise HTTPException(400, 'OpenAI not enabled for this session; use a response option')
        raw = body.text.strip()
        if not raw or len(raw) > 2000:
            raise HTTPException(400, 'Use 1–2000 characters')
        options = current_options(s)
        # Never reuse a previous proposal at the same revision after a new input.
        s.pending = None
        try:
            proposal = (s.natural.propose(raw, options) if s.natural is not None
                        else s.grounding.propose_move(raw, s.engine.state.D, options))
        except GroundingError as exc:
            raise HTTPException(422, str(exc)) from exc
        if proposal.move is None:
            return -1, proposal, raw, options
        if proposal.move not in options:
            raise HTTPException(422, 'Invalid proposed move')
        return options.index(proposal.move), proposal, raw, options

    def commit(s, index, mode, raw=None):
        rev = revision(s)
        options = current_options(s)
        if not 0 <= index < len(options):
            raise HTTPException(400, 'Option outside allowed range')
        chosen = options[index]
        # Link recorded API results to the committed move without changing its semantics.
        proposal_record = None
        if s.grounding and mode != "option":
            history = (s.natural.context(s.engine.state.D) if s.natural is not None
                       else [move_json(m) for m in s.engine.state.D])
            proposal_record = next((i for i in range(len(s.grounding.records)-1, -1, -1)
                if "index" in s.grounding.records[i]["output"]
                and s.grounding.records[i]["input"].get("history") == history
                and s.grounding.records[i]["input"].get("user_text") == raw), None)
        # Validate/activate the user move through the engine before recording it.
        try:
            if s.natural is not None:
                chosen = s.natural.advance_user(chosen, raw)
            else:
                s.engine.advance_user(chosen)
        except (GroundingError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        s.pending = None
        if raw is not None:
            s.raw_by_turn[rev + 1] = raw
        observation_record = None
        if s.llm_observations and s.natural is None:
            history = [move_json(m) for m in s.engine.state.D]
            # Include a cached response if an earlier attempt evaluated this prefix.
            observation_record = next((i for i in range(len(s.grounding.records)-1, -1, -1)
                if 'observations' in s.grounding.records[i]['output']
                and s.grounding.records[i]['input'].get('history') == history), None)
        elif s.natural is not None:
            history = s.natural.context(s.engine.state.D)
            observation_record = next((i for i in range(len(s.grounding.records)-1, -1, -1)
                if s.grounding.records[i]["input"].get("purpose") == "natural_observation"
                and s.grounding.records[i]["input"].get("history") == history), None)
        s.records.append({'revision': rev, 'chosen': move_json(chosen),
                          'input_mode': mode, 'raw': raw,
                          'proposal_record': proposal_record,
                          'observation_record': observation_record})
        # Feedback is a deterministic interface realization of the ACTUAL
        # validated observation, never an additional argument or formal move.
        def feedback(text, source, effects=()):
            s.feedback.append({'agent': 'interface', 'kind': 'feedback',
                               'topic': chosen.topic, 'topic_label': s.data.topic_labels.get(chosen.topic),
                               'text': text, 'canonical': text, 't': rev + 1,
                               'formal': False, 'source': source, 'temporal_effects': list(effects)})

        def temporal_effects():
            current = s.engine.state.M
            previous = s.engine.gamma.states[-2].M
            before, after = s.engine.semantics(previous.q), s.engine.semantics(current.q)
            effects = []
            for new in sorted(s.engine.gamma.observations[-1]):
                if new.kind not in {ObservationType.POSITIVE,ObservationType.NEGATIVE}: continue
                new_arg = current.obs[new]
                for old, old_arg in sorted(previous.obs.items()):
                    if ((new_arg,old_arg) in current.q.attacks
                            and new.topic == old.topic and new.kind != old.kind
                            and old.kind in {ObservationType.POSITIVE,ObservationType.NEGATIVE}
                            and new.time > old.time):
                        effects.append({'dependency': 'PEN' if new.kind == ObservationType.POSITIVE else 'NEP',
                                        'new_time': new.time, 'old_time': old.time, 'old_kind': old.kind.value,
                                        'old_argument': old_arg, 'before': str(before[old_arg]),
                                        'after': str(after[old_arg])})
            return effects

        def assessment():
            M = s.engine.state.M
            u = M.und[chosen.topic]
            values = s.engine.semantics(M.q)
            value = values[u]
            threshold = s.data.threshold
            reached = value >= threshold
            summary = (f" Estimated understanding: {float(value):.3f} "
                       f"(threshold {float(threshold):.3f}; "
                       f"{'reached' if reached else 'not reached'}).")
            # Mathematical upper bound for this minimal controlled EUM only.
            # Negative observations are root arguments with immutable scores.
            G = s.engine.global_eum
            attackers = {a for a,b in M.q.attacks if b == u}
            immutable = all(not any(b == a for _,b in G.q.attacks | G.q.supports) for a in attackers)
            if s.engine.observation_model == 'minimal' and G == G.minimal("minimal") and immutable and not reached:
                net_upper = prod(1-M.q.base[a] for a in attackers)
                upper = M.q.base[u] + (1-M.q.base[u])*net_upper
                if upper < threshold:
                    summary += (f" Earlier observations limit the model's attainable score "
                                f"to {float(upper):.3f}; the current threshold cannot be reached in this topic under these parameters.")
            effects = temporal_effects()
            for item in effects:
                from fractions import Fraction
                summary += (f" {item['dependency']}: {item['old_kind']} evidence from move {item['old_time']} "
                            f"changes from {float(Fraction(item['before'])):.3f} to {float(Fraction(item['after'])):.3f}.")
            return summary

        D = s.engine.state.D
        if chosen.kind == Kind.ANSWER and rev and D[-2].kind == Kind.CHECK:
            observed = {o.kind for o in s.engine.gamma.observations[-1]
                        if o.topic == chosen.topic}
            positive = ObservationType.POSITIVE in observed
            negative = ObservationType.NEGATIVE in observed
            if positive and not negative:
                feedback('Your response provides positive evidence of understanding.' + assessment(), 'check_observation', temporal_effects())
            elif negative and not positive:
                feedback('Your response provides negative evidence: further clarification may be needed.' + assessment(), 'check_observation', temporal_effects())
            else:
                feedback('I could not establish a definite result for this answer.' + assessment(), 'check_observation', temporal_effects())
        elif chosen.kind == Kind.ASSERT:
            actual = s.engine.gamma.observations[-1]
            if any(o.kind == ObservationType.DEMONSTRATE and o.topic == chosen.topic for o in actual):
                M = s.engine.state.M
                previous = s.engine.gamma.states[-2].M
                old = s.engine.semantics(previous.q)
                new = s.engine.semantics(M.q)
                k, u = M.know[chosen.topic], M.und[chosen.topic]
                feedback(
                    f"Your statement provides evidence of knowledge. Estimated knowledge: "
                    f"{float(old[k]):.3f} → {float(new[k]):.3f}; "
                    f"estimated understanding: {float(old[u]):.3f} → {float(new[u]):.3f}.",
                    "knowledge_demonstration")
            elif chosen.utterance == s.data.topic(chosen.topic).demonstrate:
                feedback("No new knowledge evidence was established for this statement.",
                         "knowledge_demonstration")
        # A resolved clarification is context for generation, not a new formal observation.
        if hasattr(s.natural, 'bind_resolution'):
            s.natural.bind_resolution(rev + 1, proposal_record, chosen)
        # No XA move comes from the LLM; pi operates over the supplied candidate space.
        if s.natural is not None:
            s.natural.advance_until_user()
            if s.natural.failure:
                feedback(s.natural.failure, "execution_failure")
        else:
            advance_chat_until_user(s.engine)
        if not any(m.agent == Agent.XA and m.kind != Kind.COMPUTE
                   for m in s.engine.state.D[rev + 1:]):
            status = s.engine.outcome.status
            text = {
                Status.SUCCESS: 'The dialogue is complete; its goal and required checks were satisfied.',
                Status.GOAL_OR_PROPERTY_FAILURE: 'The dialogue is closed, but not all required criteria were met.',
                Status.BUDGET_EXHAUSTED: 'The dialogue has reached its formal move limit.',
                Status.UNDEFINED_STRATEGY: 'No further eligible explainer move is available.',
            }.get(status, 'Your move was recorded.')
            feedback(text, 'dialogue_status')
        return state(s)

    @app.get('/', response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / 'static' / 'index.html').read_text(encoding='utf-8')

    def script(filename):
        return FileResponse(Path(__file__).parent / 'static' / filename,
                            media_type='application/javascript', headers={'Cache-Control': 'no-cache'})

    @app.get('/trace-view.js', include_in_schema=False)
    def trace_view_script():
        return script('trace_view.js')

    @app.get('/chat-view.js', include_in_schema=False)
    def chat_view_script():
        return script('chat_view.js')

    @app.get('/session-setup.js', include_in_schema=False)
    def session_setup_script():
        return script('session_setup.js')

    @app.get('/config')
    def config():
        return {'openai_available': bool(model and (client is not None or os.getenv('OPENAI_API_KEY'))),
                'scenarios': catalog, 'default_scenario': default_scenario,
                'natural_conversation_available': bool(catalog),
                'interactive_metadata_available': bool(catalog)}

    @app.post('/sessions')
    def start(body: Start):
        if body.natural_conversation and not body.use_openai:
            raise HTTPException(400, 'Natural conversation requires explicit OpenAI opt-in')
        if body.llm_observations and not body.use_openai:
            raise HTTPException(400, 'LLM observations require explicit OpenAI opt-in')
        selected = (body.scenario_id, body.scenario_version)
        # Both values are mandatory for explicit selection; the old request
        # shape still invokes the configured factory unchanged.
        scenario_args = {}
        if selected != (None, None):
            if selected not in allowed_scenarios:
                raise HTTPException(400, 'Unknown or unavailable scenario ID/version for this server')
            scenario_args = {'scenario_id': selected[0], 'scenario_version': selected[1]}
        if body.natural_conversation:
            if not catalog or default_scenario is None:
                raise HTTPException(400, 'Natural conversation requires a registered scenario factory')
            if not model or (client is None and not os.getenv('OPENAI_API_KEY')):
                raise HTTPException(400, 'Configure OpenAI before enabling natural conversation')
            from functools import partial
            try:
                make_natural_conversation = factory_for(body.natural_policy_version)
            except KeyError as exc:
                raise HTTPException(400, 'Unknown natural conversation policy version') from exc
            except ImportError as exc:
                raise HTTPException(400, 'Historical expanded-domain policy is not installed; use the default policy') from exc
            chosen = selected if scenario_args else (default_scenario['id'], default_scenario['version'])
            settings = (scenario_factory.keywords or {}) if isinstance(scenario_factory, partial) else {}
            try:
                grounding = OpenAIGrounding(model, client)
                natural = make_natural_conversation(*chosen, grounding,
                    condition=body.condition, observation_model=body.observation_model,
                    backend=settings.get('backend', 'exact'),
                    qbaf_backend=settings.get('qbaf_backend', 'reference'),
                    budget=settings.get('budget', 24))
                d, e = natural.data, natural.engine
                e.extract = guard_feedback_extraction(e.extract)
                view = describe_scenario(d)
            except (GroundingError, ValueError, ImportError) as exc:
                raise HTTPException(400, str(exc)) from exc
            sid = str(uuid4())
            s = Session(e, d, grounding, scenario_view=view, llm_observations=True,
                        natural=natural, raw_by_turn=natural.raw_by_turn)
            if hasattr(natural, 'interface_feedback'):
                natural.interface_feedback = s.feedback
            with registry_lock:
                sessions[sid] = s
            return {'session_id': sid, **state(s)}
        try:
            if body.interactive_metadata:
                if not catalog or default_scenario is None:
                    raise ValueError('Metadata profile requires a registered scenario factory')
                from functools import partial
                from adaptive_explanations.xai.model_metadata import make_interactive_scenario
                chosen = selected if scenario_args else (default_scenario['id'], default_scenario['version'])
                settings = (scenario_factory.keywords or {}) if isinstance(scenario_factory, partial) else {}
                e, d, oracle = make_interactive_scenario(body.condition,
                    observation_model=body.observation_model, scenario_id=chosen[0],
                    scenario_version=chosen[1],
                    **{k: settings[k] for k in ('budget','backend','qbaf_backend','weights','extract_override') if k in settings})
            else:
                e, d, oracle = scenario_factory(body.condition, observation_model=body.observation_model, **scenario_args)
            if scenario_args and (d.scenario_id, d.version) != selected:
                raise ValueError('Scenario factory did not return the selected identity')
            view = describe_scenario(d)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.controlled_policy_version == 4:
            configure_chat(e, d)
        elif body.controlled_policy_version == 5:
            from adaptive_explanations.strategies.controlled_adaptive import configure_adaptive_chat
            configure_adaptive_chat(e, d)
        elif body.controlled_policy_version == 6:
            from adaptive_explanations.strategies.controlled_assessment import configure_assessment_chat, interactive_assessments
            d = interactive_assessments(d)
            configure_assessment_chat(e, d)
        else:
            raise HTTPException(400, 'Unknown controlled dialogue policy version')
        grounding = None
        if body.use_openai:
            if not model or (client is None and not os.getenv('OPENAI_API_KEY')):
                raise HTTPException(400, 'Configure OPENAI_MODEL and OPENAI_API_KEY before enabling API use')
            try:
                grounding = OpenAIGrounding(model, client)
                if body.llm_observations:
                    e.extract = FrozenTransformation(grounding.observation_extractor(chat_rubric(d, oracle)))
            except ImportError as exc:
                raise HTTPException(503, 'OpenAI dependency not installed') from exc
        e.extract = guard_feedback_extraction(e.extract)
        sid = str(uuid4())
        s = Session(e, d, grounding, scenario_view=view, llm_observations=body.llm_observations)
        with registry_lock:
            sessions[sid] = s
        return {'session_id': sid, **state(s)}

    @app.get('/sessions/{sid}')
    def read(sid: str):
        s = get(sid)
        with s.lock:
            return state(s)

    def abstention(s, proposal, raw):
        if hasattr(s.natural, 'record_exchange'):
            # This entry is committed only on Send, including review-first
            # mode with no proposal to confirm. The formal revision is unchanged.
            idx = len(s.grounding.records) - 1
            reply = s.natural.record_exchange(raw, idx)
            return {'reply': reply, 'state': state(s), 'routing_exchange': True}
        return {'reply': 'I could not map that message to a supported dialogue move. Please rephrase or select an option. No formal move was recorded.', 'state': state(s)}

    @app.post('/sessions/{sid}/interpret')
    def interpret(sid: str, body: Interpret):
        """Optional confirmation-first mode; never commits a formal move."""
        s = get(sid)
        with s.lock:
            idx, proposal, raw, _ = propose(s, body)
            if idx >= 0:
                s.pending = {'revision': body.revision, 'index': idx, 'raw': raw}
            result = {'index': idx, 'reason': proposal.reason, 'revision': revision(s),
                      'response_id': proposal.response_id}
            if idx < 0 and hasattr(s.natural, 'record_exchange'):
                result.update(abstention(s, proposal, raw))
            return result

    @app.post('/sessions/{sid}/message')
    def message(sid: str, body: Interpret):
        """The Send action authorizes commitment of one legal grounded move.
        An abstention does not advance formal time, scores, or evidence.
        """
        s = get(sid)
        with s.lock:
            idx, proposal, raw, _ = propose(s, body)
            if idx < 0:
                return {'accepted': False, 'reason': proposal.reason, **abstention(s, proposal, raw)}
            return {'accepted': True, 'state': commit(s, idx, 'natural_language_send', raw)}

    @app.post('/sessions/{sid}/turn')
    def turn(sid: str, body: Submit):
        s = get(sid)
        with s.lock:
            check(s, body.revision)
            pending = s.pending
            confirmed = bool(body.confirm and pending and pending['revision'] == body.revision
                             and pending['index'] == body.index)
            if body.confirm and not confirmed:
                raise HTTPException(409, 'No matching interpretation to confirm')
            return commit(s, body.index, 'confirmed_interpretation' if confirmed else 'option',
                          pending['raw'] if confirmed else None)

    @app.post('/sessions/{sid}/abort')
    def abort(sid: str):
        s = get(sid)
        with s.lock:
            if s.engine.outcome.status == Status.RUNNING:
                s.engine.abort()
                s.abort_requested = True
            s.pending = None
            return state(s)

    @app.get('/sessions/{sid}/trace')
    def trace(sid: str):
        s = get(sid)
        with s.lock:
            if s.natural is not None:
                from adaptive_explanations.replay.natural import export_natural
                return export_natural(s.natural, s.records, s.feedback, s.scenario_view)
            record = export(s.engine, s.data, grounding_records=(s.grounding.records if s.grounding else []) + s.records)
            record['interface_policy'] = s.engine.chat_policy
            record['observation_model'] = s.engine.observation_model
            record['interface_feedback'] = list(s.feedback)
            record['scenario_view'] = s.scenario_view
            from adaptive_explanations.replay.verification import formal_source_sha256, runtime_versions
            record['replay_manifest'] = {
                'version': 4, 'scenario': s.data.scenario_id, 'scenario_version': s.data.version,
                'operation_evidence': s.data.evidence_registry.manifest() if s.data.evidence_registry is not None else None,
                'natural_language_enabled': s.grounding is not None,
                'observation_extraction': 'recorded_llm' if s.llm_observations else 'rubric',
                'abort_requested': s.abort_requested,
                'formal_source_sha256': formal_source_sha256(),
                'runtime_versions': runtime_versions(),
            }
            if s.data.metadata.get('interaction_profile') == 'model_metadata_v1':
                from adaptive_explanations.xai.model_metadata import PROFILE, source_sha256
                record['replay_manifest'].update(version=5, interaction_profile=PROFILE,
                                                 interaction_source_sha256=source_sha256())
            if s.engine.chat_policy == 'adaptive_controlled_v1':
                from adaptive_explanations.strategies.controlled_adaptive import source_sha256 as adaptive_source_sha256
                record['replay_manifest'].update(version=6, adaptive_strategy_source_sha256=adaptive_source_sha256())
            if s.engine.chat_policy == 'adaptive_controlled_v2':
                from adaptive_explanations.strategies.controlled_assessment import source_sha256 as assessment_source_sha256
                record['replay_manifest'].update(version=7, adaptive_strategy_source_sha256=assessment_source_sha256())
            return record

    @app.post('/replay/verify')
    def replay_verify(body: dict):
        """Verify submitted trace in a new local engine, without using any session or API."""
        record = body.get('trace')
        if isinstance(record, dict) and record.get('interface_policy') in BY_NAME:
            from adaptive_explanations.replay.natural import verify_natural
            return verify_natural(record, qbaf_backend=body.get('qbaf_backend', 'recorded'))
        if isinstance(record, dict) and isinstance(record.get('replay_manifest'), dict) and record['replay_manifest'].get('version') in (5, 6, 7):
            from adaptive_explanations.replay.metadata import verify_metadata_trace
            return verify_metadata_trace(record, qbaf_backend=body.get('qbaf_backend', 'recorded'))
        from adaptive_explanations.replay.verification import verify_trace
        return verify_trace(record, qbaf_backend=body.get('qbaf_backend', 'recorded'))

    # Combined client: the same session API, chat behaviour and read-only trace.
    @app.get('/workspace', response_class=HTMLResponse)
    def combined_workspace():
        return (Path(__file__).parent / 'static' / 'workspace.html').read_text(encoding='utf-8')

    # Read-only inspector. The existing chat and dialogue endpoints are unchanged.
    @app.get('/inspector', response_class=HTMLResponse)
    def inspector():
        return (Path(__file__).parent / 'static' / 'inspector.html').read_text(encoding='utf-8')

    @app.get('/inspector/sessions')
    def inspector_sessions():
        with registry_lock:
            entries = list(sessions.items())
        # A lightweight head prevents repeated full trace export when the
        # session has not changed. Only read state under the existing lock.
        heads = {}
        for sid, s in entries:
            with s.lock:
                heads[sid] = {
                    'revision': revision(s),
                    'status': s.engine.outcome.status.value,
                    'records': len(s.records) + (len(s.grounding.records) if s.grounding else 0),
                    'scenario_view': s.scenario_view,
                }
        return {'sessions': [sid for sid, _ in entries], 'heads': heads}

    return app
