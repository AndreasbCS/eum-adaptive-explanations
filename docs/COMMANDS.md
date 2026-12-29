# Commands and migration

The root contains three Python entry points. Run them from the repository root. Start a new checkout in a fresh directory to keep old local scripts and generated results separate.

## Application and Spyder

The no-argument integrated application uses SHAP, QBAF-Py and the same optional private settings at `~/.adaptive-explanations/openai.json`. To restart it, stop the previous server with Ctrl+C in the server console. On Windows this is the separate console opened by the integrated launcher.

```python
# First press Ctrl+C in the previous server console, if one is running.
from pathlib import Path
root = Path("C:/Projects/adaptive-explanations")
runfile(str(root / "run_app.py"), wdir=str(root))
```

Open [the combined workspace](http://127.0.0.1:8766/workspace). For a controlled demo in the console, use `args="demo"`. The [README](../README.md) also explains how to start a reference server without either optional backend.

The same `runfile` pattern works for trials and tests.

```python
runfile(str(root / "run_experiments.py"), args="pilot", wdir=str(root))
runfile(str(root / "run_tests.py"), args="--suite core", wdir=str(root))
```

## Old filenames

Replace the filename with the corresponding command and keep any remaining arguments. The dispatcher accepts the original plan runner's no-argument, `--plan`, `--verify` and `--output` forms. To inspect plan-specific help use `python run_experiments.py pilot --help`. The reference application commands also remain available through `python -m adaptive_explanations`.

| Previous script | Replacement |
| --- | --- |
| `run_web_integrated.py` | `python run_app.py` |
| `run_project.py` | `python run_app.py <command>` |
| `run_tests.py` | `python run_tests.py` |
| `run_experiments.py` | `python run_experiments.py pilot` |
| `analyze_experiments.py` | `python run_experiments.py analyze` |
| `run_dialogue_ablations.py` | `python run_experiments.py ablation` |
| `run_dialogue_ablation_comparison.py` | `python run_experiments.py ablation-comparison` |
| `run_dialogue_ablation_runtime.py` | `python run_experiments.py ablation-runtime` |
| `analyze_ablations.py` | `python run_experiments.py analyze-ablations` |
| `run_scaled_dialogues.py` | `python run_experiments.py scaled-dialogues` |
| `run_scaled_dialogue_runtime.py` | `python run_experiments.py scalability` |
| `run_iris_benchmark.py` | `python run_experiments.py iris` |
| `run_iris_task_evaluation.py` | `python run_experiments.py iris-tasks` |
| `analyze_iris_task_intermediate.py` | `python run_experiments.py iris-progress` |
| `run_explanation_quality.py` | `python run_experiments.py quality` |
| `analyze_dialogue_quality.py` | `python run_experiments.py analyze-quality` |
| `run_iris_llm_study.py` | `python run_experiments.py llm-study` |
| `run_iris_llm_policy_comparison.py` | `python run_experiments.py llm-policy` |
| `run_attainability.py` | `python run_experiments.py attainability` |
| `run_dialogue_evaluation.py` | `python run_experiments.py dialogue-evaluation` |
| `run_eum_structure.py` | `python run_experiments.py eum-structure` |
| `run_eum_scalability.py` | `python run_experiments.py eum-scalability` |
| `run_evidence_acquisition.py` | `python run_experiments.py evidence` |
| `run_temporal_experiment.py` | `python run_experiments.py legacy-temporal` |
| `run_iris_demo.py` | `python run_experiments.py legacy-iris` |
| `run_iris_llm_evaluation.py` | `python run_experiments.py legacy-llm` |
| `run_iris_llm_evaluation_keyed.py` | `python run_experiments.py legacy-llm-keyed` |

If an older notebook, plot note or message refers to one of these files, use the mapping above. To keep saved file-based shortcuts working, this optional command generates 25 local forwarding scripts at the project root.

```bash
python -m experiments.legacy.launchers
```

The generated scripts are ignored by Git. Repeating the command leaves identical files alone. It refuses to overwrite a differing file. Existing shell and Spyder invocations are the intended compatibility surface. For Python integrations, import the implementation module directly.

## Resuming prior runs

New Iris runs record the shared launcher and the current source paths. Because the earlier code included launcher filenames in its source manifests, a recorded run can resume across this particular reorganisation only if its full source maps match a reviewed transition in `configs/compatibility/iris_launchers.json`. The table pins pairs of digests of the sorted filename-to-hash maps for the benchmark, task study, matched study, selector and quality extensions. The pins cover the standalone launchers, the three-launcher repository and the modular release. An extension whose bytes stayed unchanged also needs an explicit matching pair for the recorded generation. Every nested source map must come from the same supported generation and match its recorded successor. Version and runtime fields are still checked, and plans and receipts retain their own checks. The old manifest is kept intact. A warning identifies when this compatibility path is used.

Keep an independent copy of the run before resuming. Use the original release and recorded environment if any check fails. For a different study design or runtime, choose a fresh output directory. For read-only progress analysis, use `iris-progress --source PATH`. The formal dialogue and replay policies are unchanged.
