# Trace and offline replay verification

Export a dialogue from the workspace Session menu. Its trace records the formal move sequence, observations, argument strengths, attacks and supports, evidence, operation mappings and outcome. It also contains the applicable policy and replay manifest, scenario identity and version, and provenance. Natural-conversation traces record the language interpretations and reviewed presentation candidates required to reproduce the formal execution.

The workspace can load a trace without replacing a live session and inspect its sequence and EUM at each time step. The Verify action submits the selected trace to the local verifier. The standalone `/inspector` view also displays exported traces.

## Command-line verification

From the repository root, choose the verifier corresponding to the trace:

```bash
# Deterministic CLI demo
python -m adaptive_explanations replay results/demo_trace.json

# Controlled web archives (legacy base policy)
python -m adaptive_explanations.replay path/to/trace.json

# Controlled interactive metadata/topic/assessment policies
python -m adaptive_explanations.replay.metadata path/to/trace.json

# Natural conversation
python -m adaptive_explanations.replay.natural --trace path/to/trace.json
```

The web replay endpoint dispatches based on the replay manifest and policy. Where supported, `--qbaf-backend reference` uses the exact reference semantics for comparison; `recorded` uses the recorded backend. External recorded backend dependencies must be available for that backend. See each verifier's `--help` for options.

## Verification contract

The current natural policy has replay manifest version 18, and the current controlled focused-assessment policy version 7. Earlier policy and trace formats are retained via explicitly versioned implementations and compatibility fingerprints. A verifier reconstructs the appropriate scenario, formal engine and strategy; compares recorded evidence provenance, actual transitions, observations and outcome; and rejects an incompatible trace or mismatch. Natural replay verifies execution conditional on the recorded language inputs, candidate proposals and review/observation outputs, without new OpenAI calls. It does not independently establish linguistic truth or human understanding.

Source hashes protect compatibility, not authenticity. A trace is not a digital signature. Do not edit historical fingerprints, and use the recorded dependency environment for exact replay. Older traces lack some later provenance fields and cannot retroactively attest to them. The programmatic compatibility layers are in `replay/replay_compat.py`, `replay/experiment_replay_compat.py` and `replay/terminology.py`.

Archived manifests keep their original logical filenames. [Source resolution](../../adaptive_explanations/compatibility/sources.py) locates the current files. A manifest from an earlier release can match a [pinned transition](../../adaptive_explanations/compatibility/layout.json) only when the complete previous and current source fingerprints match the recorded pair for that profile. The natural policy catalogue is included in new source maps. For earlier natural traces the approved predecessor digests cover the repository and modular layouts. The verifier still checks the replayed state. Never regenerate the pins to bypass a mismatch.

Trace files and receipts can contain sensitive user utterances and generated explanations. They are local research artifacts and should not be committed without review.

The optional historical expanded-domain policy (natural version 3) needs its original routing and domain modules. Those files were absent from the source distribution. Current sessions use a different policy.
