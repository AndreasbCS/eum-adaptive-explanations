# Historical experiments

These designs remain executable for comparison with earlier work. They are grouped here so that new users can start with the [main studies](../RESEARCH.md). The application and existing experiment import paths are retained for reproducibility.

| Design | Command | Purpose |
| --- | --- | --- |
| Synthetic pilot | `python run_app.py experiment --output results/original_pilot` | Original 20 scripted runs and bounded model check |
| Temporal dependencies | `python run_experiments.py legacy-temporal` | Compare fixed response histories under different EUM profiles |
| [Iris case study](IRIS_CASE_DEMONSTRATION.md) | `python run_experiments.py legacy-iris` | Single-case demonstration and trace verification |
| List-format pilot | `python run_experiments.py legacy-llm --help` | Historical recipient format |
| Keyed pilot | `python run_experiments.py legacy-llm-keyed --help` | Structured recipient replies also used by the matched study |

The two LLM pilots use distinct response protocols. Keep separate output directories and set explicit request caps before running either. Help commands do not make API calls. See the [Iris task guide](../studies/IRIS_TASK_EVALUATION.md) and [matched study](../studies/IRIS_LLM_STUDY.md).

The [empirical plan](EMPIRICAL_PLAN.md) describes proposed human evaluation. The [annotation template](annotation_template.jsonl) is an example schema.
