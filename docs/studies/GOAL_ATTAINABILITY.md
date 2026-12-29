# Goal attainability for the completeness criterion

This is a read-only diagnostic alongside the request-responsiveness implementation.
It does **not** change the EUM, the dialogue protocol, the termination condition,
the strategy, the assessment bank, the goal criterion, or existing experiment files.

## Formal scope

The registered completeness experiments use a minimal EUM with a selected
dependency profile, uniform per-topic priors and observation weights, DF-QuAD,
and the goal `all(U(c) >= threshold)`. A successful dialogue additionally
requires the formal termination and properties (including faithful coverage).
This diagnostic is for that concrete criterion, **not** all possible EUMs,
all possible gradual semantics, or the actionability criterion.

The scripted user opens each audit topic once, responds using the declared
per-topic response profile, and supplies no independent demonstrations (DK).
A request affects N, not U. No cross-topic influence is present in the
minimal construction. Times matter through temporal order only.
An unclassified answer consumes moves but activates no PU/NU observation.

### Optimistic bound

Let k, u and p be the base strengths of knowledge, understanding, and a
positive observation. For m positive observations, ignoring every negative
observation, the upper bound is

    B(m) = 1 - (1-u)(1-k)(1-p)^m.

This is exact for an all-positive history. In the declared minimal EUM, K has
no active incoming support in the absence of demonstrations; positive
observation arguments can only lose strength through attacks. DF-QuAD's
aggregate at U cannot exceed the support-only aggregate from K and m
positive arguments of base strength p; the influence function is
nondecreasing in that aggregate. Thus B(m) is a sound optimistic upper bound
for mixed histories with at most m positives, for all four experimental
dependency profiles.

For a threshold theta, the smallest finite m satisfying B(m) >= theta is
computed exactly. If no finite m works (e.g. p=0 and the initial value is
below theta), the result is null. A positive weight of 1 suffices with one
positive observation. The special case theta=1 is handled exactly.

For a fixed available positive count m > 0, the necessary favourable
weight condition (if the initial strength is below theta) is

    p >= 1 - ((1-theta)/((1-u)(1-k)))^(1/m).

A certified rational enclosure of its lower limit is returned (width at most
2^-20); this is not a sufficient weight condition in the presence of attacks.
At k=.4, u=.2, p=.6, the initial U is .52; one, two, three purely positive
observations respectively give .808, .9232, .96928. At theta=.95, at least
three positive observations are necessary. If only two are possible, p must
be at least approximately .6772514; if only one is possible, p must be at
least .8958333. These are mathematical parameter conditions, not
calibration recommendations.

### Exact bounded response-prefix relaxation

For each topic with q declared assessments and an assumed maximum a uses of
each assessment, allow up to q*a completed CHECK/ANSWER pairs. The cap is an
explicit **diagnostic assumption**, not a new protocol rule: max_attempts is
part of the existing tie-break and is not a general formal eligibility limit.
The recorded checks are independently checked against this assumption.
A separate favourable upper bound also ignores that cap entirely.

For each possible number of responses, take the corresponding prefix of
the configured scripted response profile. Calculate U after that prefix
using the existing minimal EUM constructor and exact DF-QUAD evaluator.
Negative observations and PEN/NEP are included, rather than treating all
positive evidence as simultaneously undiminished. The maximum over prefix
lengths is important: the final value can be lower than an earlier value.

For a budget b, the relaxation charges 2*n+1 moves for an assessed topic
with n > 0 responses (OPEN, plus each CHECK and ANSWER); zero for an
initially satisfied topic without responses. All other costs, protocol
scheduling, faithfulness and closure are deliberately ignored. A simultaneous
goal state in a real scripted dialogue implies a tuple of topic prefixes
with costs no greater than b. Therefore impossibility in the relaxation
implies impossibility under the stated assumptions; feasibility in the
relaxation is **not** sufficient for actual dialogue reachability.

The highest jointly attainable threshold in this relaxation is computed by
considering each distinct prefix strength as a candidate, finding the
minimum prefix length reaching it in each topic, and comparing the
sum of the necessary move costs with b. If the threshold is attainable,
the diagnostic also provides the necessary minimum relaxed move budget.

Exact evaluation is bounded at eight responses per topic, because fractions
in temporal mixed histories can grow rapidly. If the permitted horizon is
larger, the diagnostic may still certify impossibility by the favourable
bound or certify an available relaxed witness; otherwise it returns
`undetermined_exact_horizon`. It never pretends that a truncated search
is an exhaustive impossibility proof. The minimum favourable count search
has an explicit resource limit of 1024; unusually extreme configurations
raise an error rather than providing a false conclusion. The extended
prefix search of length eight is a separate counterfactual, ignoring
the current assessment cap and budget, and yields the minimum response
count and corresponding optimistic number of assessments if a crossing
exists. A null count here means no crossing within that horizon.

### Actual strategy execution

The existing experiment runner supplies a constructive witness when a
recorded exact trajectory reaches the goal; successful termination is
recorded separately. The diagnostic checks every saved U against the
reduced EUM at every step, plus the response profile, assessment identities
and usage cap. It compares archive record digests and complete experiment
manifests, and only processes batches matching the current formal and
experiment source fingerprints or an explicitly pinned compatible scenario-registration
transition. It skips other older source versions explicitly.
It does not rerun or certify the original external model/LLM environment;
the existing strict replay command remains separate. For reference
DF-QuAD comparison is exact; an external recorded backend is compared
with tolerance 1e-10. Saved exact scores are used for diagnostic
classification. Records beyond the exact history limit fail explicitly.

## Running in Spyder

Run from the repository root with development dependencies.
It only adds files. No API key, server, or new package installation is needed.
Set the project root once:

    root = "/path/to/adaptive-explanations"

Run the new unit tests:

    import unittest
    suite = unittest.defaultTestLoader.discover(
        root + "/tests", pattern="test_attainability.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()

Analyse all compatible, complete experiment batches in results/experiments:

    runfile(root + "/run_experiments.py", args="attainability", wdir=root)

Alternatively, supply one experiment directory with --results or a ZIP
containing experiment folders under experiments/ with --archive.

Run a design-only capacity sweep (24 configurations, no new dialogues):

    runfile(root + "/run_experiments.py",
            args="attainability --plan configs/experiments/goal_attainability_capacity.json",
            wdir=root)

Run 16 controlled dialogues, varying threshold, positive weight and script:

    runfile(root + "/run_experiments.py",
            args="--plan configs/experiments/goal_attainability_validation.json",
            wdir=root)

The runner prints the new experiment directory. Analyse that directory alone:

    runfile(root + "/run_experiments.py",
            args='attainability --results "results/experiments/<new-run-id>"',
            wdir=root)

Every diagnostic creates a fresh directory under results/attainability.
The output contains summary.json, trials.csv, topics.csv and details.json.
Exact rationals are retained as strings (e.g., 101/125); use Fraction to
convert to numeric values. The detailed JSON includes each exact prefix.
Do not mix the relaxed status with the recorded outcome.

## Initial results

The original evaluation checked 202 records across six source-matched batches after the responsiveness change. Four earlier batches were excluded.

| Batch | Trials | Unattainable (relaxation) | Feasible (relaxation) | Observed goal reached |
|---|---:|---:|---:|---:|
| Pilot | 8 | 2 | 6 | 6 |
| Parameter sensitivity | 18 | 2 | 16 | 11 |
| Dependency ablation | 32 | 20 | 12 | 12 |
| Presentation preference ablation | 16 | 0 | 16 | 16 |
| Factorial ablation | 64 | 16 | 48 | 48 |
| Temporal stress ablation | 64 | 64 | 0 | 0 |
| Total | 202 | 104 | 98 | 93 |

All recorded assessment caps respected; all recorded strengths matched.
Forty impossibility certificates remain valid under the favourable bound
even if the assessment-use cap is removed (given the configured move budget
and response profile). The remaining certificates are explicitly conditional
on the bounded response model. Five sensitivity cases are relaxed-feasible
but not reached: they require four scripted responses per topic in this
relaxation, whereas the current assessment-selection path does not obtain
the required evidence. This identifies a strategy/assessment-availability
question rather than proving the formal goal inconsistent.

For the normative profile at threshold .95 with two assessments per topic
and two uses allowed per assessment, the exact maximum per topic (and the
highest joint threshold within this relaxation) is .808 for
positive_then_negative and .62417152 for alternating. The nominally more
favourable negative_then_positive profile reaches at most .93856 with four
responses; five responses give .975424, requiring at least 22 moves across
two topics in the deliberately optimistic move-cost model. Merely changing
max_attempts from 2 to 3 permits that prefix in the relaxation, not necessarily
in the real strategy. The design-only capacity sweep (24 configurations)
finds 4 relaxed-feasible and 20 unattainable configurations.

Controlled strategy-validation runs: 16/16 formal audits and replays,
10 successful, 2 aborted, 4 budget-exhausted. Eleven configurations are
relaxed-feasible; one of them does not reach the goal. The five others are
unattainable under the declared cap. Selected results at theta=.95:

| Response profile | p=.6 | p=.9 |
|---|---|---|
| positive | aborted (relaxed-feasible) | success |
| negative_then_positive | aborted (unattainable) | success |
| alternating | budget exhausted (unattainable) | budget exhausted (unattainable) |
| positive_then_negative | budget exhausted (unattainable) | success |

These are counterfactual sensitivity results, not estimates of human
understanding. Increasing p or lowering theta merely to obtain a successful
status would change what counts as attaining the goal. Additional
assessments should address genuinely distinct aspects or unresolved
misunderstandings; repeating confirmations only to accumulate support
would not be an empirically valid intervention. Future work can test
a better assessment/strategy policy against independent comprehension
measures and use exhaustive protocol-constrained reachability where tractable.
