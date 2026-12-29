# Focused evidence acquisition and assessment

This is the current interactive strategy for natural and controlled web dialogues.

## Behavior

Both interactive realizations now distinguish insufficient understanding from
exhausted assessment opportunities. The shared topic scheduler still gives
priority to a pending user OPEN or ASK. After answering it, the system continues
the topic strategy, closes sufficiently understood topics when appropriate,
and resumes unfinished open topics using the existing need-strength ordering.
Explicit user closure is respected.

For an unfinished topic, the strategy tries a bounded corrective presentation
after a negative assessment, solicits a substantive demonstration via a
topic-specific XA CLARIFY, and uses distinct XA CHECK prompts concerning
previously presented evidence. A clarification is a formal move, not an
interface-only message. The user can respond with a UA ASSERT, or instead ASK,
OPEN or CLOSE whenever legal. If the check or demonstration prompt is interrupted
by another topic, it can be resumed later. A substantive assertion triggers DK
only if the existing rubric or natural-language observation extractor identifies
a DEMONSTRATE observation; the prompt creates no observation. A CHECK is evaluated
only from the subsequent actual same-topic UA ANSWER.

The natural policy derives stable assessment facets from the typed evidence
supporting actual PRESENT moves, such as a feature's signed attribution,
the reference probability, the counterfactual input change or model metadata.
Questions are finite, evidence-scoped templates (not fixed substantive model
answers). New explicit requests still use reviewed natural-language generation
with the actual conversation. An assessment after a presentation prefers a newly
available facet of that presentation. On a negative answer a failed check may
be retried after different reviewed explanation material, up to the existing
attempt limit. Previously positively or uncertainly answered checks are not
automatically repeated to accumulate observations. Typed evidence attached
to a presentation is a provenance proxy, not a proof of which facts were
understood or of their actual verbalization.

The controlled policy makes a separate interactive copy of the scenario's
assessment bank with additional typed-fact confirmation questions. Its
demonstration prompts correspond to the existing canonical ASSERT option.
Existing scripted experiments continue using the original scenario definitions,
not the extended bank.

A demonstration opportunity is bounded (one solicitation plus at most one
resumption of that solicitation following an interruption); an existing DK
observation for the topic prevents another automatic solicitation. If the bank
of meaningful assessments and alternative explanation opportunities is exhausted
while understanding is still insufficient, the strategy explicitly asks
which aspect to revisit instead of repeatedly soliciting confirmations or
pretending the threshold has been reached. It cannot guarantee that the
threshold is attainable under arbitrary feedback or weights. The dialogue
budget remains enforced.

## Example with reference semantics

With the default synthetic scenario, PEN+NEP, and threshold 0.8, a negative
then positive answer gives U = 0.616. A subsequent substantive demonstration
raises K from 0.4 to 0.76 and U to 0.7312. A distinct positive assessment then
raises U to 0.89248. The simulator tests do not establish human understanding;
these are exact internal DF-QuAD strengths from the indicated observations.

## Compatibility

The formal protocol, EUM dependencies, weights, semantics, goal, criteria and
experimental policies are unchanged. The shared web setup selects
`natural_conversation_v14` and `adaptive_controlled_v2` (HTTP session policy
versions 14 and 6 respectively). Historical direct-API defaults and explicit
policy versions remain unchanged. The new natural and controlled replay
manifests are versions 18 and 7. Offline reexecution validates the scheduling
policy and recorded commitments without calling OpenAI. Natural replay is
conditional on recorded reviewed candidate presentations and extracted
observations; it does not prove that the LLM's interpretation is semantically
correct. Older traces keep their original policy and source fingerprints.

## Verification

Run the shared interactive strategy and focused assessment tests with:

    python run_tests.py --suite conversation
    python run_tests.py --suite ui

The tests use reference semantics, exact XAI and deterministic mocked LLM responses. They verify the scheduling and formal conformance, not live LLM output quality or human comprehension.
