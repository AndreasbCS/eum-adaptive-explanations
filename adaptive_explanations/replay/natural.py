"""Recorded-candidate replay of the optional natural dialogue, without LLM calls.

Reconstruct the original model and lazily recompute *only* recorded operations.
Replay is conditional on recorded natural-language observations and reviewed
candidate claims; it does not certify their linguistic truth or that all
possible natural-language candidates were considered.
"""
from adaptive_explanations.compatibility.sources import pinned, source_path
import json
from hashlib import sha256
from pathlib import Path
from math import isclose

from adaptive_explanations.language.policies import BY_NAME, BY_VERSION
from adaptive_explanations.language.evidence_review import evidence_cards, scoped_fallback
from adaptive_explanations.language.scoped import scoped_routing_reply, validate_route, RouteChoice
from adaptive_explanations.language.route_choice import allowed_routes, canonical_route
from adaptive_explanations.language.metadata import (
    hybrid_routes, canonical_hybrid_route, hybrid_reply, hybrid_fallback,
)
from adaptive_explanations.language.question import question_routing_reply
from adaptive_explanations.language.guidance import (
    guidance_topics, guidance_routes, canonical_guidance_route,
)
from adaptive_explanations.language.feedback import LOCAL_SOURCE, local_route_output, explicit_feedback
from adaptive_explanations.language.intent import (
    MAPPING_SOURCE, intent_payload, decide_route, clarification_payload, route_output,
)
from adaptive_explanations.core.dialogue import Agent, Kind, Move, PROTOCOL_VERSION
from adaptive_explanations.core.eum import Observation, ObservationType, fraction
from adaptive_explanations.core.engine import FrozenTransformation, Status, audit_trace
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.replay.trace import export


# Public aliases used by earlier replay clients.
POLICY = BY_VERSION[1].name
POLICY_V2 = BY_VERSION[2].name
POLICY_V3 = BY_VERSION[3].name
POLICY_V4 = BY_VERSION[4].name
POLICY_V5 = BY_VERSION[5].name
POLICY_V6 = BY_VERSION[6].name
POLICY_V7 = BY_VERSION[7].name
POLICY_V8 = BY_VERSION[8].name
POLICY_V9 = BY_VERSION[9].name
POLICY_V10 = BY_VERSION[10].name
POLICY_V11 = BY_VERSION[11].name
POLICY_V12 = BY_VERSION[12].name
POLICY_V13 = BY_VERSION[13].name
POLICY_V14 = BY_VERSION[14].name


def canonical(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, allow_nan=False))


# Keep the original verifier identifiers for older manifest formats.
V1_VERIFIER_SHA256 = "0459f2201a2667895c4ad37e682fc61c48b8a61c2a0254fdc94e6cbad7af8c25"


V2_VERIFIER_SHA256 = "ec6c0ecc5cacc8ae94afe658c0d811dbb437551d4e0c3ba8cc119437c86fb6d6"


V3_VERIFIER_SHA256 = "c98595d0d4a135bc78c9776e820f1ac7a87f2310ca316ccec950d13002006344"


V4_VERIFIER_SHA256 = "96fbcab25ef0376ef17eea192d47e9b1250c7398fd9b86cd45e38a05be7838f1"


V5_VERIFIER_SHA256 = "adb23815a05ab1df49815cf177de68906c1e35db5cd578504370583b07556903"


V6_VERIFIER_SHA256 = "719cb11173daff4637d5a1e6c4525bc4fd2069308afb88b4e2966e52dde21d3e"


V7_VERIFIER_SHA256 = "4592244f7be9f45624e2bb715b3142b0128d6bcd94e6269b0fc35e3132cac85a"


V8_VERIFIER_SHA256 = "650822efc9ab750e6f681a2888455d76a72c2772bc0b4fd706bcab52534cb220"


V9_VERIFIER_SHA256 = "0ef60d71527c69526ff99155ef8c3a20a92d6156122811291aa32ee030a94f43"
V9_GUIDANCE_SHA256 = "0ff06f0a8e7b56c777a576b9b0dd1cd2aed12a66c7c39f6a47c731e64fcf9f41"


V10_VERIFIER_SHA256 = "72aad33bb8b1b2dce2e244328c091f5e1426fc601e0c610626bef23ac71ebcc1"


V11_VERIFIER_SHA256 = "5271b03b0d1f06b1a47821d46b7b0fb0feb14a9fd3dfdcaa1b973d6c8d3ea2e4"

V12_VERIFIER_SHA256 = "a76482ef6d5e8e6155da94a52f739d16962b2e5996fbaa3f6f63672f7d4f4614"

V13_VERIFIER_SHA256 = "1f978e520db61e2546e38ac36d836a68138975268dd8c056d013f05ae445abab"

_VERIFIERS = {
    1: V1_VERIFIER_SHA256,
    2: V2_VERIFIER_SHA256,
    3: V3_VERIFIER_SHA256,
    4: V4_VERIFIER_SHA256,
    5: V5_VERIFIER_SHA256,
    6: V6_VERIFIER_SHA256,
    7: V7_VERIFIER_SHA256,
    8: V8_VERIFIER_SHA256,
    9: V9_VERIFIER_SHA256,
    10: V10_VERIFIER_SHA256,
    11: V11_VERIFIER_SHA256,
    12: V12_VERIFIER_SHA256,
    13: V13_VERIFIER_SHA256,
}


def source_fingerprint(policy=POLICY_V12):
    from adaptive_explanations.replay.verification import formal_source_sha256
    profile = BY_NAME.get(policy)
    if profile is None:
        raise ValueError("Unsupported policy")
    result = formal_source_sha256()
    for name in profile.sources:
        result[name] = sha256(source_path(name).read_text(encoding="utf-8").encode()).hexdigest()
    if profile.version in _VERIFIERS:
        result["conversational_replay.py"] = _VERIFIERS[profile.version]
    if profile.version == 9:
        result["conversational_guidance.py"] = V9_GUIDANCE_SHA256
    return result


def export_natural(conversation, user_records=(), feedback=(), view=None):
    e, d = conversation.engine, conversation.data
    audit_trace(e)
    record = export(e, d, grounding_records=list(conversation.grounding.records) + list(user_records))
    policy = e.chat_policy
    profile = BY_NAME[policy]
    batches = []
    for prefix, moves in sorted(e.strategy.batches.items(), key=lambda p: len(p[0])):
        batches.append({"prefix": len(prefix), "candidates": [
            {"move": move_json(m), "claims": sorted(map(str, conversation.claims(prefix + (m,)))),
             **({"origin": conversation.presentation_origins.get(prefix + (m,))}
                if profile.version >= 2 else {})}
            for m in moves]})
    record.update(interface_policy=policy, interface_feedback=list(feedback), scenario_view=view)
    record["replay_manifest"] = {
        "version": profile.manifest, "policy": policy, "scenario": d.scenario_id, "scenario_version": d.version,
        "condition": conversation.condition, "operation_evidence": d.evidence.manifest(),
        "candidate_batches": batches, "observation_extraction": "recorded_natural",
        "natural_language_enabled": True, "raw_by_turn": {str(t): v for t,v in conversation.raw_by_turn.items()},
        "observation_classifications": conversation.observation_records,
        "selection_notes": conversation.selection_notes, "failure": conversation.failure,
        "formal_source_sha256": source_fingerprint(policy),
        **({"routing_exchanges": conversation.routing_exchanges,
            "resolved_requests": conversation.resolved_requests} if profile.version >= 3 else {}),
    }
    return canonical(record)


def require(condition, message):
    if not condition:
        raise ValueError(message)



def verify_route_choice(record, normalized):
    inp = record["input"]
    options, previous = inp["options"], inp["clarifications"]
    require(inp["allowed_routes"] == allowed_routes(options, previous),
            "Route selection space mismatch")
    require(normalized == canonical_route(record["raw_route_output"], options, previous),
            "Canonical route differs from recorded selection")



def verify_hybrid_choice(record, background):
    inp = record["input"]
    options, previous = inp["options"], inp["clarifications"]
    require(inp["background_metadata"] == background, "Background metadata context mismatch")
    require(inp["allowed_routes"] == hybrid_routes(options, previous, background),
            "Hybrid route selection space mismatch")
    out = canonical_hybrid_route(record["raw_route_output"], options, previous, background)
    require(out == record["output"], "Canonical hybrid route differs from recorded selection")
    return out


def verify_guidance_choice(record, background, catalogue, *, strict_formal=True):
    inp = record["input"]
    options, previous = inp["options"], inp["clarifications"]
    require(inp["background_metadata"] == background, "Background metadata context mismatch")
    topics = guidance_topics(catalogue, options)
    require(inp["guidance_topics"] == canonical(topics), "Guidance topic catalogue mismatch")
    require(inp["allowed_routes"] == guidance_routes(options, previous), "Guidance selection space mismatch")
    out = canonical_guidance_route(record["raw_route_output"], options, previous, topics,
                                   strict_formal=strict_formal)
    require(out == record["output"], "Canonical guidance differs from recorded selection")
    return out


def verify_local_feedback_route(record):
    """A local record must reproduce exactly; an explicit local reply may
    not claim to have come from an unconstrained external route instead."""
    expected = local_route_output(record["input"])
    local = record.get("source") == LOCAL_SOURCE
    require(local == (expected is not None), "Explicit check-feedback route provenance mismatch")
    if local:
        require(record.get("model") == LOCAL_SOURCE and record.get("response_id") is None
                and record.get("raw_route_output") == expected,
                "Local check-feedback route differs from deterministic rule")


def verify_intent_route(record, api, index):
    """Recompute the semantic-to-legal mapping from its two exact API records.

    This validates recorded agreement and mapping, not the linguistic truth
    of the two model classifications.
    """
    verify_local_feedback_route(record)
    if record.get("source") == LOCAL_SOURCE:
        require("intent_records" not in record and "clarification_record" not in record,
                "Local check feedback must not have language-intent records")
        return
    require(record.get("source") == MAPPING_SOURCE and record.get("model") == MAPPING_SOURCE
            and record.get("response_id") is None, "Missing local intent mapping provenance")
    inp = record["input"]
    ids = record["intent_records"]
    reply_id = record["clarification_record"]
    require(isinstance(ids, list) and len(ids) == 2 and all(type(i) is int for i in ids),
            "Expected two intent records")
    linked = ids + ([] if reply_id is None else [reply_id])
    require(all(type(i) is int for i in linked)
            and linked == list(range(index-len(linked), index)) and linked[0] >= 0,
            "Invalid intent-record positions")
    outputs = []
    for review, i in zip((False, True), ids):
        r = api[i]
        require(r["input"] == intent_payload(inp, review=review)
                and "source" not in r and "raw_route_output" not in r,
                "Intent interpretation context mismatch")
        outputs.append(r["output"])
    decision = decide_route(inp, *outputs)
    clarification = None
    if reply_id is not None:
        r = api[reply_id]
        require(r["input"] == clarification_payload(inp, *outputs, decision)
                and "source" not in r and "raw_route_output" not in r,
                "Generated intent clarification context mismatch")
        clarification = r["output"]
    require(record["raw_route_output"] == route_output(decision, clarification),
            "Recorded route differs from agreed semantic interpretation")


def verify_natural(record, qbaf_backend="recorded"):
    report = {"verified": False, "status": "mismatch", "offline": True, "api_calls_made": 0,
              "formal_audit": False, "moves_checked": 0, "states_checked": 0,
              "scope_note": "Replay of recorded candidate batches, observations and claims; "
                            "recomputes recorded XAI operations, not linguistic truth or global language-space optimality."}
    try:
        require(__debug__, "Run without Python -O")
        m = record["replay_manifest"]
        policy = m["policy"]
        profile = BY_NAME.get(policy)
        require(profile is not None and m["version"] == profile.manifest
                and record["interface_policy"] == policy, "Unsupported natural dialogue manifest")
        version = profile.version
        routing = version >= 3
        require(record["dialogue_protocol"] == PROTOCOL_VERSION and record["trace_schema_version"] == 3,
                "Protocol/schema mismatch")
        if version == 3:
            require(all(source_path(name).is_file()
                        for name in ("conversational_routing.py", "conversational_domains.py")),
                    "Historical expanded-domain policy files are not installed")
        current = source_fingerprint(policy)
        recorded = m["formal_source_sha256"]
        require(recorded == current or pinned(policy, recorded, current), "Source fingerprint mismatch")
        budget = record["budget"]
        turns = record["turns"]
        require(type(budget) is int and 1 <= budget <= 128 and isinstance(turns, list) and len(turns) <= budget,
                "Invalid dialogue budget")
        original_backend = {"dfquad": "reference", "qbaf_py_dfquad": "qbaf-py"}[record["semantics"]]
        backend = original_backend if qbaf_backend == "recorded" else qbaf_backend
        require(backend in ("reference", "qbaf-py"), "Unsupported semantics backend")
        if version == 3:
            from adaptive_explanations.conversational_routing import routing_reply
        conv = profile.create(
            m["scenario"], m["scenario_version"], None, condition=m["condition"],
            budget=budget, backend=record["model_metadata"]["xai_backend"],
            qbaf_backend=backend, observation_model=record["observation_model"],
        )
        data = conv.data
        e = conv.engine
        if version >= 5:
            require(isinstance(record["interface_feedback"], list), "Invalid interface feedback")
            for f in record["interface_feedback"]:
                require(type(f["t"]) is int and 1 <= f["t"] <= len(turns)
                        and isinstance(f["text"], str) and f.get("formal") is False
                        and f.get("agent") == "interface" and isinstance(f["kind"], str),
                        "Invalid interface feedback entry")
            conv.interface_feedback = record["interface_feedback"]
        require(canonical(data.metadata) == record["model_metadata"], "Prediction task/provenance mismatch")
        literal = {str(x): x for x in e.vocab.evidence}
        require(record["result_function"] == {op: sorted(map(str, r)) for op,r in data.results.items()},
                "Declared result mapping mismatch")
        require(record["operation_mapping"] == {c: sorted(ops) for c,ops in e.vocab.ops.items()},
                "Topic-operation mapping mismatch")

        def move(obj):
            return Move(Agent(obj["agent"]), Kind(obj["kind"]), obj["topic"], obj["utterance"],
                        frozenset(literal[x] for x in obj["evidence"]), obj["operation"])

        D = tuple(move(t["move"]) for t in turns)
        obs = {}
        for i, t in enumerate(turns):
            require(t["t"] == i+1, "Invalid turn index")
            O = frozenset(Observation(ObservationType(o["kind"]), o["topic"], o["time"])
                          for o in t["observations"])
            z = D[i]
            if z.agent == Agent.UA and z.kind in {Kind.OPEN, Kind.ASK}:
                require(O == {Observation(ObservationType.REQUEST, z.topic, i+1)}, "Missing request observation")
            elif z.agent == Agent.UA and z.kind == Kind.ASSERT:
                require(O <= {Observation(ObservationType.DEMONSTRATE, z.topic, i+1)}, "Invalid demonstration")
            elif z.agent == Agent.UA and z.kind == Kind.ANSWER and i and D[i-1].kind == Kind.CHECK:
                require(len(O) <= 1 and O <= {Observation(k, z.topic, i+1)
                                              for k in (ObservationType.POSITIVE, ObservationType.NEGATIVE)},
                        "Invalid feedback observation")
            else:
                require(not O, "Unexpected observation")
            obs[D[:i+1]] = O
        e.extract = FrozenTransformation(lambda prefix: obs[tuple(prefix)])
        raw = {int(t): v for t,v in m["raw_by_turn"].items()}
        for i,v in raw.items():
            require(1 <= i <= len(D) and D[i-1].agent == Agent.UA and isinstance(v,str) and v.strip(),
                    "Invalid raw user utterance")
            if D[i-1].kind in {Kind.ASK, Kind.ASSERT, Kind.ANSWER}:
                require(D[i-1].utterance == v, "Raw text differs from the committed formal utterance")
        conv.raw_by_turn.update(raw)
        api = [r for r in record["grounding_records"] if "input" in r and "output" in r]
        user_records = [r for r in record["grounding_records"] if "chosen" in r]
        expected_ua = {i for i,z in enumerate(D) if z.agent == Agent.UA}
        require(len(user_records) == len(expected_ua) and {r["revision"] for r in user_records} == expected_ua,
                "Missing or duplicate committed user record")

        def checked_route(idx, revision, *, committed):
            """Validate a proposal against its recorded prefix before binding it."""
            proposal = api[idx]
            inp = proposal["input"]
            if version >= 9:
                out = verify_guidance_choice(proposal, conv.background, data.topic_catalog(),
                                             strict_formal=version == 9)
            elif version == 7:
                out = verify_hybrid_choice(proposal, conv.background)
            else:
                out = RouteChoice.model_validate(proposal["output"]).model_dump()
            previous = conv.pending_context(revision)
            require(inp.get("clarifications") == previous
                    and inp.get("topics") == canonical(data.topic_catalog())
                    and inp.get("feature_names") == data.metadata["feature_names"]
                    and (not committed or all(x["proposal_record"] < idx
                         for x in conv.routing_exchanges if x["revision"] == revision)),
                    "Recorded clarification resolution context mismatch" if committed
                    else "Routing exchange context mismatch")
            if version >= 5:
                require(inp.get("chat_history") == conv.conversational_history(D[:revision]),
                        "Committed proposal chat history mismatch" if committed
                        else "Routing chat history mismatch")
            if version >= 12:
                verify_intent_route(proposal, api, idx)
            elif version >= 11:
                verify_local_feedback_route(proposal)
            if version in (6, 8):
                verify_route_choice(proposal, out)
            if version == 8:
                require(inp["background_metadata"] == conv.background, "Background metadata context mismatch")
            validate_route(out, inp["options"], previous)
            return out

        # Reconstruct the interface-only exchanges and their bindings before
        # replaying candidate generation. Validate each against recorded routing.
        if routing:
            exchanges = m["routing_exchanges"]
            require(isinstance(exchanges, list), "Invalid routing exchange log")
            last_revision, last_index = -1, -1
            for x in exchanges:
                rev, idx = x["revision"], x["proposal_record"]
                require(type(rev) is int and last_revision <= rev <= len(D)
                        and (rev in expected_ua or rev == len(D))
                        and type(idx) is int and last_index < idx < len(api),
                        "Invalid routing exchange position")
                r = api[idx]
                inp = r["input"]
                require(inp.get("purpose") == "natural_move" and inp.get("user_text") == x["raw"]
                        and inp.get("history") == conv.context(D[:rev]),
                        "Routing exchange context mismatch")
                out = checked_route(idx, rev, committed=False)
                expected_reply = (out["clarification"] if version >= 9
                                  else question_routing_reply(out, data.topic_catalog()) if version == 8
                                  else hybrid_reply(out, data.topic_catalog(), conv.background) if version == 7
                                  else scoped_routing_reply(out, data.topic_catalog()) if version in (4, 5, 6)
                                  else routing_reply(out))
                require(out["index"] == -1 and x["disposition"] == out["disposition"]
                        and x["reply"] == expected_reply, "Routing exchange reply mismatch")
                if version >= 9:
                    require(x.get("topic_ids") == out["topic_ids"], "Guidance topic references mismatch")
                if version == 7:
                    require(x.get("background_key") == out.get("background_key"),
                            "Background metadata selection mismatch")
                conv.routing_exchanges.append(x)
                last_revision, last_index = rev, idx
        for r in user_records:
            i = r["revision"]
            require(r["chosen"] == move_json(D[i]) and r["raw"] == raw.get(i+1),
                    "Committed user record differs from dialogue")
            idx = r.get("proposal_record")
            if r["raw"] is not None:
                require(type(idx) is int and 0 <= idx < len(api), "Missing recorded move proposal")
                p = api[idx]
                require(p["input"].get("purpose") == "natural_move"
                        and p["input"].get("user_text") == r["raw"]
                        and p["input"].get("history") == conv.context(D[:i]),
                        "Recorded move proposal context mismatch")
                if routing:
                    checked_route(idx, i, committed=True)
                    conv.bind_recorded_resolution(i+1, p, D[i])
                chosen = p["output"]["index"]
                require(type(chosen) is int and 0 <= chosen < len(p["input"]["options"]), "Invalid proposal index")
                resolved = conv.user_move(move(p["input"]["options"][chosen]), r["raw"])
                require(resolved == D[i], "Recorded proposal differs from committed move")
            idx = r.get("observation_record")
            if version >= 11 and D[i].kind == Kind.ANSWER and i and D[i-1].kind == Kind.CHECK:
                tag = explicit_feedback(D[i].utterance)
                if tag is not None:
                    expected = frozenset() if tag == "none" else frozenset({
                        Observation(ObservationType(tag), D[i].topic, i+1)})
                    require(idx is None and obs[D[:i+1]] == expected,
                            "Deterministic check-feedback observation mismatch")
                else:
                    require(idx is not None, "Missing language observation record for free-text answer")
            if idx is not None:
                require(type(idx) is int and 0 <= idx < len(api), "Invalid recorded observation index")
                a = api[idx]
                classification = a["output"]["observation"]
                expected = frozenset() if classification == "none" else frozenset({
                    Observation(ObservationType(classification), D[i].topic, i+1)})
                require(a["input"].get("purpose") == "natural_observation"
                        and a["input"].get("history") == conv.context(D[:i+1])
                        and expected == obs[D[:i+1]], "Observation record differs from formal observation")
        if version >= 11:
            classified = []
            for i, z in enumerate(D):
                if z.agent == Agent.UA and (z.kind == Kind.ASSERT or
                        (z.kind == Kind.ANSWER and i and D[i-1].kind == Kind.CHECK)):
                    observed = obs[D[:i+1]]
                    classified.append({"t": i+1, "classification": next(iter(observed)).kind.value if observed else "none"})
            require(m["observation_classifications"] == classified,
                    "Observation classification log differs from committed observations")
        if routing:
            require(canonical(conv.resolved_requests) == m["resolved_requests"], "Resolved request log mismatch")
        saved = {}
        origins = {}
        for item in m["candidate_batches"]:
            i = item["prefix"]
            require(type(i) is int and 0 <= i <= len(D) and i not in saved, "Invalid or duplicate candidate prefix")
            candidates = []
            for entry in item["candidates"]:
                z = move(entry["move"])
                require(z.agent == Agent.XA and z not in candidates, "Invalid or duplicate explainer proposal")
                claims = frozenset(literal[c] for c in entry["claims"])
                require((z.kind == Kind.PRESENT and bool(claims) and claims <= z.evidence) or
                        (z.kind != Kind.PRESENT and not claims), "Unsupported recorded candidate claim")
                if z.kind == Kind.PRESENT:
                    allowed_ops = data.topic(z.topic).operations
                    allowed = frozenset().union(*(data.results[o] for o in allowed_ops))
                    require(z.evidence <= allowed, "Candidate evidence outside topic")
                conv.claim_map[D[:i]+(z,)] = claims
                if version >= 2:
                    origin = entry["origin"]
                    require((z.kind == Kind.PRESENT and origin in {"llm_review", "typed_fallback"})
                            or (z.kind != Kind.PRESENT and origin is None), "Invalid presentation origin")
                    if version >= 8 and z.kind == Kind.PRESENT:
                        require(origin == "llm_review", "Question-driven policy requires reviewed generation")
                    origins[D[:i]+(z,)] = origin
                candidates.append(z)
            saved[i] = tuple(candidates)
        actual_xa = {i for i,z in enumerate(D) if z.agent == Agent.XA}
        if record["outcome"]["status"] == "undefined_strategy":
            actual_xa.add(len(D))
        # A failure may leave a prepared but uncommitted final batch.
        require(actual_xa <= saved.keys() and set(saved) <= actual_xa | {len(D)}, "Missing or extraneous candidate batch")

        def provider(state):
            candidates = saved[len(state.D)]
            e.register_utterances(*(z.utterance for z in candidates))
            for z in candidates:
                if z.kind == Kind.PRESENT:
                    require(z.evidence <= state.K, "Candidate refers to unacquired evidence")
                    history = conv.context(state.D)
                    facts = conv.facts_for(state, z.topic)
                    ids = set(map(str,z.evidence))
                    claims = set(map(str,conv.claims(state.D + (z,))))
                    if version >= 2:
                        require(ids == claims, "Reviewed evidence must equal claim references")
                        aliases, cards = evidence_cards(facts)
                        target = data.metadata["target_class_name"]
                        question = conv.request_text(state.D, z.topic)
                        if origins[state.D+(z,)] == "typed_fallback":
                            fallback = (hybrid_fallback if version == 7 else scoped_fallback)(z.topic, question, facts, target)
                            require(fallback is not None and fallback == (z.utterance, frozenset(ids)),
                                    "Recorded deterministic fallback differs from computed rendering")
                            continue
                        def matches_v2(r, purpose):
                            inp = r["input"]
                            matches = (inp.get("purpose") == purpose and inp.get("history") == history
                                       and inp.get("facts") == cards and inp.get("target") == target
                                       and inp.get("topic") == data.topic(z.topic).description
                                       and inp.get("request" if purpose == "natural_present" else "question") == question)
                            if version >= 8 and matches:
                                context = conv.presentation_context(state, z.topic)
                                matches = all(inp.get(k) == v for k,v in context.items())
                                if purpose == "natural_present" and matches:
                                    expected = conv.generation_payload(state, z.topic, cards)
                                    matches = all(isclose(float(inp[k]), expected[k], abs_tol=1e-10, rel_tol=0)
                                                  for k in ("estimated_knowledge", "estimated_understanding", "estimated_need"))
                            return matches
                        proposals = [p for r in api if matches_v2(r,"natural_present")
                                     for p in r["output"]["candidates"][:3]
                                     if p["text"].strip() == z.utterance
                                     and set(p["evidence_ids"]) and set(p["evidence_ids"]) <= aliases.keys()]
                        require(bool(proposals), "Candidate has no recorded valid generation")
                        require(any(matches_v2(r,"natural_review")
                                    and r["input"]["candidate"] == z.utterance
                                    and r["output"]["supported"] is True and r["output"]["relevant"] is True
                                    and any(set(p["evidence_ids"]) == set(r["input"]["proposed_evidence_ids"])
                                            for p in proposals)
                                    and set(r["output"]["required_evidence_ids"]) <= aliases.keys()
                                    and {aliases[k] for k in r["output"]["required_evidence_ids"]} == ids
                                    for r in api),
                                "Candidate has no matching constrained claim review")
                        continue
                    def matches(r, purpose):
                        inp = r["input"]
                        return (inp.get("purpose") == purpose and inp.get("history") == history
                                and inp.get("facts") == facts and inp.get("topic") == data.topic(z.topic).description)
                    require(any(matches(r,"natural_present") and any(
                        p["text"].strip() == z.utterance and set(p["evidence_ids"]) == ids
                        for p in r["output"]["candidates"][:3]) for r in api),
                        "Candidate has no matching recorded generation")
                    require(any(matches(r,"natural_review") and r["input"]["candidate"] == z.utterance
                                and r["output"]["supported"] is True and r["output"]["relevant"] is True
                                and set(r["output"]["claims"]) == claims for r in api),
                        "Candidate has no matching recorded claim review")
            if version >= 13:
                expected = conv.scheduled_candidates(state, lambda _, topic: tuple(
                    z for z in candidates if z.kind == Kind.PRESENT and z.topic == topic))
                require(tuple(dict.fromkeys(expected)) == tuple(candidates),
                        "Recorded candidate batch violates topic scheduling or novelty policy")
            return candidates

        e.strategy.provider = provider
        def verify_options_at_prefix(i):
            if version < 11:
                return
            linked = [x["proposal_record"] for x in conv.routing_exchanges if x["revision"] == i]
            linked += [r["proposal_record"] for r in user_records
                       if r["revision"] == i and r.get("proposal_record") is not None]
            if linked:
                options = canonical([move_json(z) for z in conv.options()])
                require(all(api[j]["input"]["options"] == options for j in linked),
                        "Recorded routing options differ from actual legal options")

        for i,z in enumerate(D):
            verify_options_at_prefix(i)
            require(e.outcome.status == Status.RUNNING, "Move after termination")
            require(e.state.D == D[:i], "Prefix mismatch")
            if z.agent == Agent.UA:
                require(e.forced_user(), "User move at non-user scheduling point")
                e.register_utterances(z.utterance)
                e.advance_user(z)
            else:
                require(e.advance_explainer() == z, "Selected move differs from recorded maximal strategy")
            report["moves_checked"] = i+1
        verify_options_at_prefix(len(D))
        status = record["outcome"]["status"]
        if status == "undefined_strategy" and e.outcome.status == Status.RUNNING:
            e.advance_explainer()
        if status == "aborted" and e.outcome.status == Status.RUNNING:
            e.abort()
        audit_trace(e)
        require(canonical(data.evidence.manifest()) == m["operation_evidence"], "Computed evidence/cache history mismatch")
        reconstructed = canonical(export(e, data))
        # Score representations can vary between exact and double arithmetic.
        for key in ("condition", "budget", "global", "evidence_universe", "result_function",
                    "outcome", "dialogue_protocol", "operation_mapping", "dependency_validation"):
            require(reconstructed[key] == record[key], "Formal trace mismatch: " + key)
        for t, r in zip([reconstructed["initial"], *reconstructed["turns"]],
                        [record["initial"], *turns]):
            require(t.keys() == r.keys(), "State field mismatch")
            for key in t:
                if key == "strengths":
                    require(t[key].keys() == r[key].keys() and all(
                        isclose(float(fraction(v)), float(fraction(r[key][a])), abs_tol=1e-10, rel_tol=0)
                        for a,v in t[key].items()), "Strength mismatch")
                else:
                    require(t[key] == r[key], "State mismatch: " + key)
        report.update(verified=True, status="verified", formal_audit=True,
                      states_checked=len(D)+1, outcome=record["outcome"],
                      message="Recorded conversational computation, strategy and formal states reproduced.")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, AssertionError, RuntimeError,
            ImportError, OverflowError) as exc:
        report["message"] = f"{type(exc).__name__}: {exc}"
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Offline verification of a natural conversational trace")
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--qbaf-backend", choices=("recorded", "reference", "qbaf-py"), default="recorded")
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as f:
        record = json.load(f)
    report = verify_natural(record, args.qbaf_backend)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
