# Adaptive explanation dialogues · Experimental results

The two experiments address different questions. The first asks when the explainer can reach its formal goal under controlled feedback. The second asks how much a simulated user can do with the information presented. In the second experiment, task scores are calculated independently of the explainer's estimate of understanding.

| Question | Results | Source records |
|---|---|---|
| How does execution time scale with the number of topics? | [Runtime PDF](figures/execution_time.pdf) | [4,900 measurements](scalability/runtime_repetitions.csv) |
| Could a different strategy have reached the goal? | [Capacity PDF](figures/goal_capacity.pdf) | [Capacity partition](tables/capacity.csv) |
| Which dependencies and strategy choices affect attainment? | [Ablations PDF](figures/ablation_goal_attainment.pdf) | [Rates](scalability/unified_summary.csv) and [paired differences](scalability/relative_summary.csv) |
| How do six strategies compare on Iris? | [Quality PDF](figures/quality_criteria_common_budget_compact.pdf) | [Terminal results](tables/terminal.csv), [curve values](tables/quality_curves.csv) and [paired effects](tables/contrasts.csv) |

## Reproduce the analysis offline

From the repository root, use the project's development environment. For a fresh environment, first run `python -m pip install -r requirements-dev.txt`. Then run

```bash
python -m experiments.paper-2027 --recompose
```

This checks the archived files, reconstructs the probability and topic-count sweeps from the single-topic outcomes, verifies the recorded threshold sweep and timing summaries, and scores the Iris task records. It compares all four derived tables with the checked-in copies and writes the regenerated CSVs, PNGs and vector PDFs to a new directory under `results/paper-2027/`. Omit `--recompose` to skip reconstruction of the two large sweeps.

The [analysis code](../../../experiments/paper-2027/) runs without credentials or network access. It reuses recorded measurements and selector decisions. It does not time the current machine, regenerate LLM responses or replay the original dialogue text. Plot rendering may vary with the installed fonts and Matplotlib version.

## Experiment 1 · Goal attainment and scalability

Each generated problem has independent topics and three assessment items per topic, each usable twice. The goal requires every topic to reach the specified understanding threshold. Matching strategies on the same response streams isolates differences in the evidence relations, assessment order and stopping decisions.

| Execution time | Goal capacity |
|---|---|
| ![Median time in milliseconds against the topic count on a logarithmic time axis](figures/execution_time.png) | ![Share of streams in which the goal is attained, remains feasible or is excluded by the assessment limit](figures/goal_capacity.png) |

**Execution time.** Seven technical repetitions per configuration give the median and interquartile range. At 100 topics the median was 203.94 ms for adaptive and 135.04 ms for fixed assessment with threshold stopping. The benchmark used an alternating negative and positive script on the restricted generated problem. All timing runs ended in a formal abort. The timings exclude interactive application and API latency. See the [timing protocol](scalability/runtime_manifest.json).

**Capacity.** At five topics, threshold 0.90 and positive-response probability 0.90, adaptive attained the goal on 5,256 of 10,000 streams. On another 3,212 streams a feasible assessment sequence existed. The remaining 1,532 were excluded by the available assessments. This separates failure of the policy from lack of attainable evidence under the tested conditions.

![Goal attainment under seven treatments by feedback probability, threshold and number of topics](figures/ablation_goal_attainment.png)

**Ablations.** The panels vary one parameter around a positive-response probability of 0.90, threshold of 0.80 and five topics. They contain 201, 96 and 100 settings respectively, with 10,000 matched streams per setting. Bands are pointwise 95% Wilson intervals for individual rates. Overlapping curves are drawn at their observed values.

- In the explanation user model, PEN lets later positive feedback weaken earlier negative feedback. NEP applies the reverse relation. At the reference setting, removing PEN reduced attainment from 94.20% to 58.15%. At threshold 0.89, removing NEP increased it from 52.56% to 79.28%.
- At 100 topics, fixed assessment with threshold stopping attained 73.86% against 31.22% for adaptive. Removing remedial presentations left attainment unchanged throughout these grids. Scripted responses cannot change in response to a better explanation.

The [factorial study](scalability/summary.json) crossed four dependency profiles, four strategies and two thresholds. The probability and topic sweeps comprise 9,632 cells and 96.32 million **composed outcomes**. The computation reused [2,048 local histories](scalability/local_histories.csv). The archive includes [48 full-engine audits](scalability/exhaustive_reference.json) and [2,048 composition checks](scalability/composition_validation.json). The separate [comparison study](scalability/comparison_summary.json) adds the threshold sweep. In the paired CSV, `difference` is treatment minus full adaptive in fractions. Multiply by 100 for percentage points (pp). Its interval uses the paired discordance counts.

Additional analyses cover [assessment budgets](scalability/budget_summary.csv), [conditional contrasts](scalability/paired_contrasts.csv) and [changes in argument strengths](scalability/strength_reversal_magnitude.csv). For the design and original run commands see [dependency and strategy ablations](../DIALOGUE_ABLATIONS.md) and [matched comparisons](../DIALOGUE_ABLATION_COMPARISON.md).

## Experiment 2 · Explanation quality on Iris

The overnight study used out-of-fold predictions from decision trees on 150 Iris flowers across five folds. Four simulated user profiles per flower varied topic preferences, prior exposure, acquisition and feedback noise. Each case and profile was evaluated under six strategies in both feedback conditions. The [study design](quality/design.json) specifies the 48-move horizon and exact Shapley backend. The LLM selector used `gpt-4.1-mini-2025-04-14` to select among available actions. A simulated recipient supplied feedback and an external task bank measured performance.

The table and figure use the **3,600 informative-feedback dialogues**. Another 3,600 matched dialogues replace confirmations with unclassified answers while retaining requests. The [feedback comparison](quality/feedback_impact_terminal.csv) uses both conditions.

| Strategy | Context (%) | Transfer (%) | Fact instances | Moves |
|---|---:|---:|---:|---:|
| Adaptive | 88.5 | 52.0 | 22.9 | 18.6 |
| Static | 76.0 | 43.0 | 14.9 | 9.2 |
| Fixed single pass | 76.0 | 43.0 | 14.9 | 22.5 |
| EWMA | 86.4 | 50.4 | 20.9 | 18.7 |
| Check-and-retry | 91.1 | 57.1 | 26.7 | 27.6 |
| LLM selector | 89.0 | 59.0 | 68.9 | 21.0 |

Entries are terminal means over 600 dialogues per strategy. Context is the preference-weighted fraction of tasks answered correctly within each requested topic. Transfer is the fraction correct on 15 separate transfer tasks. Check-and-retry achieved the highest terminal context and the selector the highest transfer score. Adaptive used 66.7% fewer fact instances than the selector, computed from the unrounded means.

![Context gain over static by fact budget, immediate corrections by noise and knowledge bridging by prior exposure](figures/quality_criteria_common_budget_compact.png)

- **Context gain** compares each strategy with static on the longest dialogue prefix within each fact budget. Repeated facts count again. Terminal utility carries forward. A budget of 48 fact instances differs from the study limit of 48 formal moves.
- **Productive corrections** count negative feedback events followed by a higher task score on that topic at the next move. Adaptive recorded 341/789 and the selector 175/522, a difference of 9.69 pp. Check-and-retry recorded 459/1,617. Static has no eligible events, so its rate is undefined.
- **Knowledge bridging** counts presentations containing both retained and new facts. The proportions were 1,776/2,414 for adaptive and 2,223/5,546 for the selector. This measures continuity with simulated knowledge.

The study's planned primary outcome averages context across formal moves 1 to 48. Adaptive scored 82.05% and the selector 83.34%. With informative feedback, adaptive's worst-topic score improved by 4.13 pp and dialogues shortened by 6.04 moves relative to withheld feedback. The planned move-averaged gain contrast was close to zero (−0.005 pp). The fact-budget and event analyses complement these [planned contrasts](tables/contrasts.csv).

**Uncertainty.** Pointwise 95% intervals use 2,000 case-bootstrap resamples, keeping profiles and policies together. The two event curves pool events in overlapping windows of ±0.015 for noise and ±0.045 for exposure. In the [curve table](tables/quality_curves.csv), `n` counts cases for context and eligible events for the other panels. Terminal contrasts use the original case order and seed 20262005. Curves and the recomputed correction contrast use sorted case IDs and seed 20279650. The resulting correction interval is [5.11, 14.42] pp. An earlier draft reported [5.12, 14.35] pp. The point estimate agrees, but the earlier interval endpoints were not reproduced.

These are descriptive results for simulated users, overlapping training folds and one selector snapshot. The feedback rates condition on events generated by each policy. They do not measure human comprehension.

### Numerical records

Join the compressed CSVs by `case_id`, `profile_id`, `policy` and `condition`. For events, `t` denotes the formal move index. Pandas reads the gzip files directly.

| File | Contents |
|---|---|
| [Cases](quality/cases.csv) and [profiles](quality/profiles.csv) | Original zero-based Iris row indices, folds, classes, task order, simulated parameters and topic weights |
| [Dialogues](quality/dialogues.csv.gz) | 7,200 terminal records, including outcomes and effort |
| [Prefixes](quality/prefixes.csv.gz) | 155,226 initial and post-move states. Each `task_marks` field has a leading `b` followed by 39 binary scores in the case's `task_groups` order, including 24 topic tasks and 15 transfer tasks |
| [Feedback](quality/feedback.csv.gz) | 15,838 classified positive and negative events, with topic scores before and after the next move |
| [Presentations](quality/presentations.csv.gz) | 29,775 presentations with counts of retained and new facts |

For fresh trials see the [Iris study](../EXPLANATION_QUALITY_STUDY.md) and [dialogue analysis](../DIALOGUE_QUALITY_ANALYSIS.md). A new run with the live selector requires an API key, incurs charges and can produce different decisions. The original run recorded 11,077 calls.

## Provenance and scope

[Provenance](provenance.json) identifies the source runs, original input hashes, extraction steps and recorded software versions. [SHA256SUMS](SHA256SUMS) covers the distributed records, tables and figures. The scoped Git attributes preserve file bytes across checkouts. The figures were redrawn from the recorded data for this repository.

The public extract excludes raw conversations, API payloads, response identifiers, credentials and intermediate directories. Full dialogue replay requires the original run archives. See the [research guide](../../RESEARCH.md) for other studies.
