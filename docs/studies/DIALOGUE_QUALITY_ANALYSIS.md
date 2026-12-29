# Dialogue quality: post-hoc controllability and coherence-related analysis

This offline analysis reads existing results of the Iris explanation quality study (`iris_explanation_quality_v1`). It does not change the EUM, protocol, policies, runner or recorded provenance. No API calls, model fitting, or new experiment dialogues are made. NumPy, pandas and Matplotlib are required (already used in the existing analysis).

## Run in Spyder

From the repository root, start the script with the latest committed study automatically selected:

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="analyze-quality", wdir=root)
```

The default scans `results/explanation_quality/` for the most recently created plan with committed cases and prints the selected path. If your run used a custom `--output`, select the actual run directory explicitly:

```python
runfile(root + "/run_experiments.py",
        args='analyze-quality --source "results/explanation_quality/YOUR_RUN_FOLDER"', wdir=root)
```

**Use the parent run folder containing `plan.json` and `cases/`, not its existing `analysis/` directory**, for the complete analysis. With a saved analysis archive only, use:

```python
runfile(root + "/run_experiments.py",
        args='analyze-quality --source "C:/path/to/explanation_quality_results.zip"', wdir=root)
```

The archive mode accepts the original exported ZIP or its extracted analysis folder. It cannot identify same-item reversals, repair types, or the full utterance trace. It restricts feedback/reversal analysis to focused single-topic profiles and does not fabricate unavailable metrics. Full trace mode uses all complete matched cases and raw trial and API-receipt checksums through the original readers, without issuing any requests or refitting models; incomplete case blocks are excluded. Both modes check their input schema and matched trial identities. Full trace mode reconstructs the recipient's prior map, fact acquisitions, and feedback from the original profile key and explicitly presented facts, and checks prior agreement counters and the original would-be confirmation response. API receipts are verified locally, but this is not a new independent full formal replay.

Optional `--output` sets a new, non-existing analysis directory. `--bootstrap` overrides the original plan's bootstrap replicate count (minimum 50; use the default 2,000 for the full study). By default the output is a new timestamped folder beneath the selected run's `dialogue_quality_analysis/` (or beside the exported ZIP). Existing results are never overwritten. The output contains `dialogue_quality_results.zip`, which can be uploaded directly for discussion. It contains derived event CSVs, tabulated submetrics, bootstrap intervals, source scope, and plots as PDF and PNG; it does not contain API credentials or raw receipt payloads.

## Figures and measures

| Figure | Definition and scope |
|---|---|
| `01_controllability_feedback` | Negative vs positive response: rate of strictly immediate same-topic PRESENT, and negative response by latency. Full traces count the first same-topic PRESENT/CLARIFY before another UA move, next CHECK or same-topic closure. Prefix-only mode counts the next PRESENT before the next CHECK in focused episodes. No response in the window is included as no response, not assigned a fictitious latency. |
| `02_controllability_revisions` | Consecutive sign reversals within a topic, and in full mode separately within the identical assessment item. After negative→positive, proportion *without* immediate same-topic PRESENT; after positive→negative, proportion *with* immediate same-topic PRESENT. These are behavioural proxies only. A positive response need not preclude more helpful content, and a negative response may merit clarification/assessment. |
| `03_controllability_requests` | Latency to first same-topic PRESENT/CLARIFY following user OPEN/ASK; intervening COMPUTEs count. Grounded PRESENT fulfilment among delivered requests. Full mode observes the actual moves; prefix mode reconstructs only completely fulfilled schedules from the original fixed scheduler (unmatched schedules omitted). This is a shared-protocol diagnostic. The original study's overall request fulfilment includes planned requests not delivered. |
| `04_coherence_assessment_grounding` | Full traces only. Required facts available in prior knowledge or earlier PRESENTs, and separately required facts actually retained by the simulated recipient at each CHECK. Uses the original assessment readiness requirements, not invented presentation prerequisites. Grounding may be structural. Retention is an understanding/knowledge progression proxy, not itself Co-12 coherence. |
| `05_coherence_knowledge_progression` | Full traces: fraction of explicitly presented facts not already retained before the presentation and fraction of missing facts acquired in that presentation. Prefix mode: perfect-topic-score-before-presentation and exact repetition rates. Conditional on presentation ordinal; no extrapolation after termination. |
| `06_coherence_consistency_diagnostics` | Prior and earlier-discourse compatibility among overlapping atomic template facts (full trace only for dialogue agreement); repeated and already-perfect-topic presentations. No contradictions are expected in the same grounded bank, so this is not independent evaluation against human beliefs or domain knowledge. |
| `07_controllability_recipient_sensitivity` | Negative immediate presentation response rate across 12 equal-width bins on the original acquisition/noise design ranges. |
| `08_coherence_recipient_sensitivity` | Retained assessment requirements (full trace) or perfect-score topic presentations (prefix mode) conditional on prior-exposure and acquisition bins. |

Raw feedback events also record first direct non-compute action, response window length when a same-topic explanation occurs, any intervening other-topic presentation/clarification, and previous signs. The summary includes conditional repair latencies and cumulative response rates after negative reversals, plus the direct action distribution for raw feedback episodes. `submetric_summary.csv` includes the response rates and every figure point, with numerator, denominator, eligible event count and contributing case count. `adaptive_paired_differences.csv` uses shared case-resampling weights for differences of conditional policy rates, not a pairing of individual feedback events (event sets differ by policy). For zero denominators the measure is undefined; static has no feedback events; blank plot entries do not mean zero. Ordinal curves omit points with insufficient contributing cases (minimum 10% of committed cases, at least five when available); binned profiles require at least five cases when available. No interpolation into empty bins or carried-forward terminal event values. Figure labels identify the different scope of prefix-only mode.

### Scientific limits

- This is exploratory post-hoc analysis, conditional on the original synthetic learning model, feedback noise, assessment cap, overlapping fitted folds, and LLM snapshot. No new experimental controls, human study, or significance tests are introduced.
- Event estimates are ratios of pooled event sums (not independent observations), with pointwise percentile uncertainty from resampling whole original Iris cases and retaining all policies and profiles. Events are *policy-conditioned*. A high response rate does not prove that the feedback caused that behaviour or that a different action would be inappropriate. Distinguish exact-item and topic reversals. Neither identifies the isolated effects of PEN/NEP; that would require matched ablation or counterfactual branches.
- Assessments and facts are limited to the public benchmark templates. Actual knowledge is reconstructed using the original simulator, not inferred from EUM strengths. The data do not establish presentation-specific conceptual prerequisite satisfaction, independent domain coherence, discourse coherence of unrestricted natural language, or human beliefs. Such claims need additional annotations and experimental design.
- Requests are fixed by the original script; no changing-interest or withdrawal intervention is present.

## Tests

```python
import unittest
suite = unittest.defaultTestLoader.discover(root + "/tests", pattern="test_dialogue_quality_analysis.py")
unittest.TextTestRunner(verbosity=2).run(suite)
```
