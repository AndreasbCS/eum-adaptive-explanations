# Reproducible computational experiments

## Installation and compatibility

Install the development dependencies from the repository root using `python -m pip install -r requirements-dev.txt`. The finite experimental runner is included in this repository. It does not change the interactive application or its default policy. Use `python run_tests.py --suite research` for current regression checks. Optional external backends are selected explicitly and fail closed if unavailable. Existing recorded experiments retain their original source/runtime compatibility requirements.

## Run

In Spyder, with the installed editable package:

```python
runfile("/path/to/adaptive-explanations/run_experiments.py")
```

The default plan is `configs/experiments/pilot.json`; results go to a new
timestamped `results/experiments/<UTC timestamp>` directory and the actual path is printed.
No web server, port restart, OpenAI key or natural-language API call is needed.
The command uses the exact interventional Shapley and reference DF-QuAD
backends. A named output must not already exist. For example (first run only):

```python
runfile(
    "/path/to/adaptive-explanations/run_experiments.py",
    args='--plan configs/experiments/pilot.json --output results/experiments/local_pilot',
    wdir="/path/to/adaptive-explanations"
)
```

Offline replay of a locally generated result directory (replace the path with
the actual output name):

```python
runfile(
    "/path/to/adaptive-explanations/run_experiments.py",
    args='--verify results/experiments/local_pilot',
    wdir="/path/to/adaptive-explanations"
)
```

The equivalent shell commands are `python run_experiments.py` and
`python run_experiments.py --verify results/experiments/local_pilot`.
The annotated test logs and reference pilot in the separate results archive
were produced on the Linux evaluation environment, not on the user's Windows
installation. Fresh local runs are required to verify under Windows. Replay
requires matching dependency versions and exact source fingerprints or the
one explicitly pinned launcher path migration. Earlier experiment records
are reexecuted under that compatibility pair without editing their original
provenance. Do not change recorded metadata to bypass the check.

## Design contract

The experiment implementation has four modules:

- `experiment_design.py`: immutable validated configurations, bounded factorial
  expansion and canonical treatment/repetition identity.
- `experiment_runner.py`: versioned scenario construction, deterministic
  scripted user policy, scheduling with the existing formal dialogue engine,
  audit, export and offline reexecution.
- `experiment_metrics.py`: descriptive metrics on the resulting trajectory.
- `experiment_replay_compat.py`: explicit, pinned source compatibility for
  the launcher path revision, not a bypass for arbitrary source changes.

The experiment uses the original formal `Engine` constructor, `build_scenario`
and `configure_chat`. A fresh global EUM is constructed using the configured
priors and observation weights, **before** any dialogue move. A scenario
configuration copy supplies the threshold and retry limit. No mid-dialogue
changes of base strengths, profile, vocabulary or criterion occur. Formal
transitions, admissibility, maximality, and the normative dependency definition
are unchanged. The actual configured criterion is the existing criterion family;
`fixed` is an ablation of PRESENT ranking, not removal of the EUM. All
conditions retain the common EUM-dependent goal and tie-break and corrective
policy. The `manuscript` condition uses the original completeness criterion
as the base, with the same conversational corrective policy. The quality
conditions still use coverage and word-count proxies only.

The scheduling policy is exactly the existing `conversational_v4` chat
engine policy (a forced user turn at the initial state or after a question).
The experiment script only chooses from the actual displayed canonical
user options. It follows `scripted_per_topic_v1`: open topics once in declared
or reversed order, select response grades by count of preceding assessment
answers to that topic, and stop with **aborted** when a non-assessment turn
offers no unseen topic. This stopping rule is not a successful dialogue and
does not assert that a real user would stop. The script selects a matching
canonical answer from the assessment rubric, not a position in an option list.
Positive and negative observations are actual extracted observations;
uncertain yields no positive or negative observation.

## Experiment plan schema (version 1)

The JSON object requires `schema_version`, `defaults`, `factors`, and
`repetitions`. Defaults override the built-in TrialConfig values; factors
override those defaults for each Cartesian-product cell. Factor names are
sorted canonically; duplicate normalized settings and unknown fields are
rejected. All cells are validated before creating the output directory.
A plan allows up to 256 resolved trials and budget 1–128. Large budgets can
be computationally expensive; the default is 24. Repetitions are technical
reruns, not independent samples. This version has no random user generator.

| Parameter | Default | Allowed |
|---|---|---|
| scenario | synthetic_machine@1 | Registered explicit ID@version, currently also iris_classification@1 and @2 |
| condition | full | fixed, eum, quality, full, manuscript (as defined by the existing code) |
| observation_model | pen_nep | minimal, pen, nep, pen_nep |
| profile | positive | positive, negative_then_positive, persistent_negative, alternating, uncertain_then_positive, positive_then_negative |
| topic_order | declared | declared, reverse |
| budget | 24 | 1–128 |
| threshold | 4/5 | rational in (0,1] |
| max_attempts | 2 | 1–128 |
| base_k, base_u, base_n | 2/5, 1/5, 1/2 | rational in [0,1] |
| weight_request | 4/5 | rational in [0,1] |
| weight_positive, weight_negative, weight_demonstrate | 3/5 each | rational in [0,1] |
| xai_backend | exact | exact, shap |
| qbaf_backend | reference | reference, qbaf-py |

Rational parameters are serialized canonically (e.g. 0.8 becomes "4/5").
Use JSON strings for exact fractions and decimals. A profile only controls
responses to checks the strategy actually asks. An all-positive first
response may reach threshold and prevent a later negative: for deliberately
testing NEP on `positive_then_negative`, use a higher threshold such as
"19/20" so a later assessment is possible. Assessment counts are per topic,
not aligned by item identity across different strategies.

Example design files:

- `configs/experiments/pilot.json`: 2 tasks × 2 dependency profiles × 2 response profiles.
- `configs/experiments/dependency_ablation.json`: all four dependency profiles, four answer
  patterns and two versioned tasks (32 cells).
- `configs/experiments/presentation_preference_ablation.json`: 2×2 PRESENT preference ablation × two tasks
  × two response profiles (16 cells).
- `configs/experiments/parameter_sensitivity.json`: 3 thresholds × 2 knowledge priors × 3 positive
  observation weights (18 cells).

To use the external backends, make a **copy** of one plan and change its
defaults to `"xai_backend": "shap", "qbaf_backend": "qbaf-py"`. Run that plan
with `--plan`. Both packages must be installed. No silent fallback.

## Results and audit

Each output directory contains:

- `manifest.json`: resolved trial IDs, plan, exact source and runtime
  fingerprints, record digests, completed trial IDs, final execution status.
- `runs/<sha256>.json`: one complete record per configuration/repetition:
  trace schema 3 (nested as formal_trace), operation evidence manifest,
  exact config, source/runtime manifest, metrics and assessment history.
- `trials.csv`: one row per trial; all resolved factor settings, outcomes,
  formal/behavioural metrics and measured wall times.
- `topics.csv`: one row per trial and topic, joined by trial_id;
  initial/final estimated understanding, threshold, assessment grades and
  threshold crossing / first-negative times.
- `summary.json`: status distribution and audit/replay totals.

The run ID hashes the canonical resolved config and repetition; it is not
a random participant identifier. Design and results are written to a new
directory. Each record is audited then reexecuted independently of the
saved states/observations/results; verify compares the complete regenerated
record. The whole-directory verifier checks the design expansion, record
identity/digests, recomputed trajectories, deterministic CSV fields and
summary. Timing values are validated for format/range only, not remeasured.
A run exception fails the experiment and leaves an explicit failed manifest;
it is not silently discarded or recorded as a dialogue outcome.
A process interruption can leave a running/incomplete manifest, which is not
accepted by the complete-directory verifier. Do not execute with Python -O:
the existing invariant audit uses assertions.

The experimental record is deliberately distinct from a web dialogue
archive. Its nested formal trace is inspectable JSON, but the web replay
verifier does not understand arbitrary experimental priors and thresholds.
Use the experimental verifier, not the web import, for these records. Old
web and controlled archives keep their existing formats and verifiers.
These source fingerprints and digests detect mismatch and corruption;
they are not cryptographic signatures or proof of authenticity.

Metric definitions:

- `success`: existing engine SUCCESS (proper completion, Goal and all Phi).
  `terminal_goal` and terminal properties are meaningful only on a completed
  dialogue. Missing terminal values remain null/empty, not false.
  `goal_at_last_state` is a separate internal criterion value even on abort.
- `formal_audit_passed`: existing audit of recorded legal prefixes, induced
  models, evidence union, eligibility, maximality, faithfulness and terminal
  predicates. It can pass for an unsuccessful dialogue.
- `profile_valid` and `normative_global_eum` are distinct. Explicit ablations
  may be profile-valid without satisfying normative EUM membership.
- `compute_moves`: evidence acquisitions from fixed results; not number of
  fresh SHAP computations. `presentation_words` counts whitespace tokens.
- `repeat_checks`: repeated canonical (topic, utterance) checks.
  `remedial_presentations`: PRESENTs matching declared remedy utterances.
- `same_check_positive_after_negative`: later extracted positive for the
  same canonical check after a negative. Undefined (null) if no negative.
- `first_recovery_crossing_time`: first later upward crossing from below
  the configured threshold after a negative response. Null when absent;
  use negative_observed to distinguish no opportunity from no crossing.
- Active PEN/NEP attack counts are edge counts in the final induced model,
  not a count of repaired beliefs.
- EUM strengths are internal formal values, not probabilities or independent
  human comprehension measurements. Exact backend outputs are rational strings.
- Times include scenario build, dialogue, invariant audit and export; replay
  has a separate time. Do not compare hardware or infer online XAI latency
  from them.

## Verification performed locally

The 142 existing Python tests ran: 133 passed, 9 skipped (optional SHAP/QBAF-Py
not installed) before the path rename. All 15 experiment and migration tests
passed after the rename, including validation, default
instantiation equivalence, custom configuration, matched dependency
ablations, NEP, uncertainty, Iris confirmation, tamper detection and no
result overwrite. The default 8-cell factorial pilot ran to completion:
six formal successes and two script aborts (both negative-then-positive
minimal-profile cases). All eight records passed audit and replay; the
separate whole-directory replay reconstructed 134 states. The previous pilot
archive also passed reexecution through the renamed runner, under the explicitly
pinned compatibility pair. This establishes
behaviour on these declared scripts only, not an empirical effect on people.

## Remaining scope

No live OpenAI evaluation, independently annotated extraction data,
stochastic user simulation, human trial, calibration or complete Co-12
operationalization is included. No randomization/inferential statistical
analysis is performed on deterministic replications. Actual human outcome
studies require separate protocols and independently measured endpoints.
The new experimental runner leaves all previous isolated pilot entry points
available for backward compatibility.
