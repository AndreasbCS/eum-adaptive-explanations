# Granular topics and conjunctive explanation goals

## Scope and application design

This experiment uses the request-responsiveness and goal-attainability
implementation with one selectable application, `iris_granular@1`.
It keeps `iris_classification@2` and all previous scenario versions intact.
The model, case, training reference, result function, operation evidence registry,
EUM priors, observation weights, DF-QuAD, protocol, completion rule,
preference relation, assessment selection and chat layout are unchanged.

The first intervention splits only the broad feature attribution topic.
The counterfactual operation returns a single composite evidence atom,
so splitting it into two separate presentation targets without refining the
evidence schema would make the existing complete-presentation selector unable
to distinguish the two targets on claim identity. Keeping the counterfactual
topic intact avoids confounding this first comparison with an XAI evidence
schema change. No new computation or operation method is introduced.

| Existing scenario | Granular scenario |
|---|---|
| Attribution (two assessments) | Attribution: reference probability (one assessment) |
| | Attribution: contribution interpretation (one assessment) |
| Counterfactual (two assessments) | Counterfactual (same two assessments) |

Each new topic has its own K, U, N arguments and observations exactly as in
the original EUM definition. There are no new inter-topic relations. The
first reference explanation includes the baseline, case prediction and a
single example contribution because the existing evidence atom contains all
three. The contribution-interpretation presentation uses all attribution
atoms. The two target-claim sets are distinct and the numerical predictions
are identical to the coarse scenario. Both use the same local_attribution
operation, whose result is acquired once. The new questions and remedies
are explicit topic-specific self-report confirmations, not LLM-generated
or objective comprehension tests. No causal inference is claimed.

The existing completeness criterion already binds all scenario topic IDs:

    goal(s) iff all sigma(und(c)) >= theta for the scenario audit topics.

The set changes from two topics to three for this application; all are
required. The existing separate audit_topics_presented property and
faithfulness checks remain intact. The user must open the topics; proactive
explainer opening, topic hierarchy, cross-topic need propagation, and
arbitrary new goal structures are deliberately not introduced.

At default priors and weights, a solely positive response yields
U=101/125=.808; a negative followed by positive response yields U=77/125=.616
in the normative PEN/NEP profile. Splitting the original two-check
attribution bank into one check per granular topic thus removes the
opportunity to accumulate another positive through a distinct check on
that same topic after a negative. This is a legitimate possible limitation:
changing the topic granularity does not calibrate the evidence weights or
guarantee attainment. No extra repeat is inserted to inflate the strength.

## Local use

Run from the repository root with development dependencies.

Run in Spyder:

    root = "/path/to/adaptive-explanations"
    import unittest
    suite = unittest.defaultTestLoader.discover(root + "/tests", pattern="test*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()

When reopening the existing chat, stop the old server first (only the
listener on the local application port), then use the existing launcher.
Choose "Iris species classification — granular topics" in the scenario
selector. The original "Iris species classification" is still available.
There were no changes to HTML, CSS, the session controls, graphs or trace panels.

Offline controlled comparison (no server / API key needed):

    runfile(root + "/run_experiments.py",
            args="--plan configs/experiments/topic_granularity.json",
            wdir=root)

This runs 12 configured trials (2 scenarios x 3 response profiles x
2 move budgets). The threshold remains 4/5, max_attempts remains 2, the
normative observation model remains PEN/NEP. Each trial is formally audited
and replayed by the existing runner. Analyze the printed output directory:

    runfile(root + "/run_experiments.py",
            args='attainability --results "results/experiments/<new-run-id>"',
            wdir=root)

The previous 202 post-responsiveness records are still processable by
the goal-attainability diagnostic. The experiment verifier pins compatible
source snapshots for scenario registration compatibility. Full reexecution
is required for replay and strict recorded runtime equality remains required
for experiment replay. Earlier incompatible versions still require their
original implementation. No prior results are overwritten. Old source
snapshots cannot identify the new scenario as an existing application.

## Interpretation

This is a deterministic application-level comparison, not a pure
psychological experiment or evidence of improved human understanding.
Total declared assessment items, underlying prediction and result function
are held fixed. The granularity intervention necessarily changes what is
required for completeness, what is assessed and the wording of attribution
utterances. The per-topic scripted response profiles restart on each new
topic, so the negative-then-positive profile can introduce one additional
negative observation in the granular scenario. The comparison is not
a fixed shared sequence of user observations across scenarios.

In particular, a lower success rate for the granular scenario does not by
itself establish poorer explanations. It may reflect a more demanding
coverage/understanding requirement and less assessment capacity per topic.
The goal-attainability report gives the precise assumption-conditioned
strength bounds separately from actual dialogue outcome.

### Observed local results (exact reference backends)

| Response profile | Budget | Coarse scenario | Granular scenario |
|---|---:|---|---|
| Positive | 24 | success, 13 moves | success, 19 moves |
| Positive | 36 | success, 13 moves | success, 19 moves |
| Negative then positive | 24 | success, 23 moves | budget exhausted, 24 moves |
| Negative then positive | 36 | success, 23 moves | aborted, 29 moves |
| Persistent negative | 24 | budget exhausted, 24 moves | budget exhausted, 24 moves |
| Persistent negative | 36 | aborted, 32 moves | aborted, 35 moves |

All 12 formal audits and strict experiment replays passed; 6 goal-reaching
executions and 6 conditional impossibility certificates, with no discrepancy
between observed goal attainment and this relaxation in this particular design.
The granular negative-then-positive profile has a certified maximum of .616
for each newly split topic under the declared one-item/two-use cap, which
explains why a larger budget alone is insufficient. As before, the usage
cap is a diagnostic assumption rather than a hard formal protocol restriction.
All recorded uses respect it.

The original 202 post-responsiveness experiment trajectories were checked
again against the diagnostic through the pinned source transition;
the classifications are unchanged (93 attained, 104 unattainable under
assumptions, 5 relaxed-feasible but not observed). A previously generated
local experiment record and a previously generated web trace were also
successfully replayed. Full reexecution of the user's Windows archive was
not attempted across differing runtime versions.
