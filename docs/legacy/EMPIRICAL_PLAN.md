# Formal and empirical evaluation plan

The prototype implements the formal framework, but theoretical correctness, computational execution, estimate validity and human outcomes are distinct. Do not describe synthetic trajectories as human evidence. The following is a planned protocol rather than a completed or preregistered study.

## Study 0: conformance and formal verification (implemented first)

- Freeze manuscript hash, configuration, criterion, logical language, semantics, vocabulary and operation-result table.
- Test each definition, all provided numeric and dialogue examples, malformed moves, uncertain/missing observations, duplicate events, incompatible evidence and failure paths. Compare the exact evaluator with an independent formula and the existing QBAF-Py backend when available.
- Exhaustively model-check a finite one-topic instance, all protocol-legal UA choices and permitted speaker schedules, a fixed strategy/rubric and N=6. Report counts and terminal categories, not a claim of unbounded verification. Increase the bound and vary instantiations as feasible; analyze state explosion.
- For every run, independently replay Xᵗ, Kᵗ, protocol, eligibility, maximality, formal faithfulness and final success. Record full trace and stop reason. Use no approximative candidate pruning without a maximality-preservation proof.

## Study 1: scripted computational pilot (executed)

Five conditions (`manuscript`, `fixed`, `eum`, `quality`, `full`) × four deterministic scripted response profiles (`positive`, `counterfactual_request`, `first_negative`, `negative`). Common model, task, operations, observation weights, goal, core faithfulness, scheduler and tie-break. `fixed` still uses the EUM for the goal and tie-break; the treatment is whether EUM strengths and/or quality proxies influence presentation Pref, not whether an EUM exists. `manuscript` uses the exact completeness criterion. The task is one small synthetic decision tree and two topics. The quality variant ranks coverage of task-required claims, then shorter wording; the EUM variant uses need strength. A lexicographic rank combines them in `full`. These choices are exploratory instantiations, not a complete theory of explanation quality.

Report internal success, failure categories, content order, presentation word count, operations, formal moves, trace faithfulness and wall time. Timings include scenario setup and trace audit; do not conflate precomputed res with online XAI execution. No inference statistics or human efficacy conclusions for deterministic scripted profiles.

Scaling pilot: exact arithmetic evaluator over twelve topic/time combinations, five repeats per combination, median/min runtime and graph size. For a publishable benchmark, specify hardware, pin dependencies, warm up, run more repetitions, compare against QBAF-Py, measure strategy and solver costs separately, and include memory and confidence intervals.

## Study 2: transformation validity (not performed)

Collect domain-specific, consented, pseudonymized dialogues. Use a held-out test set after calibration; prevent participant/session leakage. Independently annotate at least two coders, then adjudicate. Freeze rubric, topic vocabulary, operation provenance, prompts and model ID. Annotate raw messages, canonical move(s), topic, evidence span, observation triples with formal move indices, and signed logical claims. Ambiguous cases may have multiple acceptable moves or abstention. Check answers against operation-specific reference rubrics; distinguish user self-report from demonstrated knowledge.

Report per-move/topic confusion matrices and macro F1; exact-set match, micro and per-observation-type precision/recall/F1; abstention coverage and error rate on nonabstained items. Report inter-annotator agreement before adjudication, prevalence and uncertainty intervals clustered by dialogue. Claim faithfulness: independently annotate all claims in realized text (not only the expected ones), then compare to formally warranted claims. Include deliberate contradiction, scope substitution, causal overstatement and omission cases. Controlled template evaluation is separate from LLM free-text realization. Use `evaluation.observation_report` for baseline set metrics; never treat mock API responses as live model evaluation.

A machine-readable template is in `annotation_template.jsonl`; it is a schema example, not data. Replace it with actual adjudicated cases before computing scores. Do not train or tune on the held-out cases.

## Study 3: construct validity and calibration (not performed)

Test whether EUM strengths relate to independently assessed knowledge, comprehension and explanation need. Before explanation, administer knowledge checks not copied into the EUM observation stream. During dialogue record observation evidence; after dialogue administer unseen comprehension and transfer items scored by a preregistered rubric by blinded raters. Reassess expressed explanation need independently. Analyze strength-outcome associations (rank correlations/regression) and uncertainty intervals; don't interpret argument strengths as probabilities without testing a calibrated mapping. Avoid evaluating the EUM using the same response observations that define its strengths. Compare multiple initial priors and observation reliabilities on calibration data, freeze choices before test data. Report sensitivity, unreachable thresholds and saturation under repeated evidence, including the first-wrong counterexample from the audit. Do not revise weights mid-dialogue.

Validate each additional Co-12 measurement separately: identify the taxonomy dimension, object of measurement (method, artifact, utterance, user-context or dialogue), operational definition, data requirements, range, missingness and validity evidence. Coverage of task-required claims and word count in this prototype are proxies only. Unmeasured components remain undefined, not zero. Do not claim a complete quality model or invent a general aggregate score. If a separate quality QBAF is introduced, explicitly justify arguments, priors, relation structure, semantics and the resulting criterion.

## Study 4: independent randomized human outcomes (not performed)

### Research questions and design

- RQ: Do EUM-informed presentation preferences improve independent transfer outcomes relative to the same core system without those preferences?
- RQ: Do quality-guided presentation preferences improve transfer and reduce effort relative to the same core?
- RQ: Is there an interaction or trade-off?

A between-participant 2×2 factorial is the most controlled initial comparison (EUM in Pref on/off × quality in Pref on/off). Preserve the shared EUM update, goal and tie-break; report this precisely as an effect of preference components. This does not isolate an entire EUM-free strategy. Static explanation and reactive LLM may be additional external baselines, not represented as strategy-induced formal conditions unless constructed accordingly. Use multiple predictive tasks/cases beyond the single toy example. Randomize/counterbalance case order and balance participant background; use identical presentation surface, terminology, evidence access, LLM and budgets where meaningful. Hide assignment, researcher trace, scoring and condition selectors from participants. Do not deploy the current unauthenticated demonstration unchanged. The `blocked_assignment` utility provides balanced allocation for pseudonym IDs; a study server must enforce assignment and audit access.

### Outcomes

Primary: independent held-out transfer accuracy (prediction of model behaviour on unseen inputs), scored by fixed objective reference. Secondary: comprehension rubric, objective task success, appropriately calibrated reliance, self-reported satisfaction, cognitive effort and time/turn count. Record formal success/failure, violated verification predicates and unsupported linguistic claims separately. Include withdrawals, failures and timeouts in intention-to-treat analysis. A criterion's internal goal does not define the external primary outcome.

### Analysis and safeguards

Predeclare the primary estimand, contrasts and model (e.g. mixed-effects logistic regression at item level with fixed EUM/quality/interactions and random participant/task intercepts where appropriate), effect sizes and confidence intervals. Handle multiplicity for secondary endpoints. Plan sample size with a small independent pilot and justified minimum effect; there is no defensible sample size yet. Include preregistered exclusion/missingness policy and sensitivity analyses. Freeze kappa/annotation procedures, task difficulty, participant consent, data-retention policy and calibrated weights before data collection. Seek applicable ethical approval and consent before recruitment. Do not log identifiable or sensitive model inputs without an approved study data policy. Explicitly document any external API model, version, prompt, costs and data-sharing conditions.

## What the current results support

The pilot demonstrates executable transitions, finite formal conformance checks, a controlled task-specific adaptation, and an important failure mechanism under the fixed EUM. It provides no evidence about human understanding, actual quality or superiority over related systems. Full scientific evaluation requires third-party backend validation, a richer domain and quality operationalizations, annotated grounding datasets and independent human data.
