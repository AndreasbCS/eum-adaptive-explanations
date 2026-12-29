# Research guide

Run studies from a source checkout with the dependencies in `requirements-dev.txt`. Pass a command from the tables below to `python run_experiments.py`. Use `--help` to list them or append `--help` to any one command. See the [migration guide](COMMANDS.md) for the previous filenames.

## Implementation map

| Package under `experiments/` | Scope |
| --- | --- |
| `common/` | Plan resolution, experiment runner, metrics, verified analysis and plots |
| `diagnostics/` | EUM structure, EUM scalability and dialogue evaluation |
| `attainability/` | Goal attainability and evidence acquisition |
| `scalability/` and `ablation/` | Generated dialogue studies, runtime measurements and ablations |
| `iris/` | Cross-validation, case construction, recipients, task execution and analysis |
| `iris_llm/` and `iris_llm_policy/` | Matched LLM recipient and selector studies |
| `explanation_quality/` and `dialogue_quality_analysis/` | Quality study and analysis of recorded dialogue events |
| `legacy/` | Earlier studies and optional historical launcher generation |

## Start here

```bash
python run_experiments.py pilot --output results/experiments/pilot
python run_experiments.py --verify results/experiments/pilot
python run_experiments.py analyze --experiment results/experiments/pilot
```

Choose an unused output directory for the pilot. It exercises eight combinations of scenario, user feedback and dependency profile.

## Main studies

| Study | Entry point / plan | Details |
| --- | --- | --- |
| Generated dialogue scale | `scaled-dialogues`, `scalability`; `configs/experiments/scaled_dialogues.json` | [Design and runtime](studies/DIALOGUE_SCALE.md) |
| Dialogue ablations and matched policy comparison | `ablation`, `ablation-comparison`, `ablation-runtime` | [Ablations](studies/DIALOGUE_ABLATIONS.md), [comparison](studies/DIALOGUE_ABLATION_COMPARISON.md) |
| Explanation quality on Iris | `quality`, `analyze-quality` | [Study design](studies/EXPLANATION_QUALITY_STUDY.md), [quality analysis](studies/DIALOGUE_QUALITY_ANALYSIS.md) |
| Iris held-out evaluation and task utility | `iris`, `iris-tasks`, `iris-progress` | [CV benchmark](studies/IRIS_CV_BENCHMARK.md), [task evaluation](studies/IRIS_TASK_EVALUATION.md) |
| Matched LLM-based recipients and policy comparison | `llm-study`, `llm-policy` | [Matched study](studies/IRIS_LLM_STUDY.md), [policy comparison](studies/IRIS_LLM_POLICY_COMPARISON.md) |

To check the quality pipeline offline without a paid API call, run the following command.

```bash
python run_experiments.py quality --mode smoke --no-llm --output results/explanation_quality/smoke
```

## Supporting diagnostics

These commands cover finite designs and diagnostic studies.

| Study | Entry point | Details |
| --- | --- | --- |
| Factorial and sensitivity experiments | `pilot`, `analyze`, `analyze-ablations` | [Plans and execution](supporting/EXPERIMENTS.md), [factorial](supporting/FACTORIAL_ABLATION.md), [analysis](supporting/EXPERIMENT_ANALYSIS.md) |
| Generated EUM structure and scalability | `eum-structure`, `eum-scalability` | [Structure](supporting/EUM_STRUCTURAL_EVALUATION.md), [timing](supporting/EUM_SCALABILITY.md) |
| Dialogue-level evaluation | `dialogue-evaluation` | [Evaluation](supporting/DIALOGUE_EVALUATION.md) |
| Goal attainability, granularity and knowledge evidence | `attainability`, `evidence` | [Attainability](studies/GOAL_ATTAINABILITY.md), [granularity](supporting/TOPIC_GRANULARITY.md), [evidence acquisition](supporting/EVIDENCE_ACQUISITION.md) |

## Historical studies

The [historical study index](legacy/README.md) lists the original synthetic experiment, temporal comparison, early Iris demonstration and two LLM pilots. The original annotation template and evaluation plan are also available there.

## Reproducibility

Keep the exact plan, recorded environment and source fingerprints, trial manifests, raw records and paired analysis data for published results. Preserve output directories outside source control or use an appropriate reviewed research-data archive. For a partially completed matched experiment, use the relevant documented analysis-only path and report the completed matched cases. LLM paid runs require explicit configuration and budget limits; use the offline smoke tests to validate the pipeline first. Do not run external API studies inadvertently.

These studies use simulated user feedback and/or LLM recipients, explicit model and evidence registries, fixed or matched response processes and external task utility. They do not validate actual human comprehension or causal human effects. Conditional estimates, repeated model folds and single model snapshots have the interpretation limits documented in each study. See [the empirical evaluation plan](legacy/EMPIRICAL_PLAN.md) for proposed human-facing validation.
