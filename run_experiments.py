"""One entry point for the research workflows. Imports only the selected study."""
from __future__ import annotations

import argparse
from importlib import import_module
from multiprocessing import freeze_support
import sys


# Command, implementation module, former filename stem, short help.
# Keep the old stem here so the optional Spyder shims use this same registry.
COMMANDS = {
    "pilot": ("experiments.common.experiment_runner", "run_experiments", "Run a plan or verify its archive (default)"),
    "analyze": ("experiments.common.experiment_analysis", "analyze_experiments", "Analyze a verified experiment"),
    "ablation": ("experiments.ablation.dialogue_ablation_study", "run_dialogue_ablations", "Run the dialogue ablation study"),
    "ablation-comparison": ("experiments.ablation.dialogue_ablation_comparison", "run_dialogue_ablation_comparison", "Compare ablation conditions"),
    "ablation-runtime": ("experiments.ablation_runtime", "run_dialogue_ablation_runtime", "Repeat timings for an existing ablation"),
    "analyze-ablations": ("experiments.common.ablation_analysis", "analyze_ablations", "Analyze factorial plans"),
    "scaled-dialogues": ("experiments.scalability.scaled_dialogue_experiments", "run_scaled_dialogues", "Generate the dialogue scaling study"),
    "scalability": ("experiments.scalability.scaled_dialogue_runtime", "run_scaled_dialogue_runtime", "Measure repeated dialogue runtimes"),
    "iris": ("experiments.iris.iris_benchmark", "run_iris_benchmark", "Run the cross-validated Iris benchmark"),
    "iris-tasks": ("experiments.iris.iris_task_evaluation", "run_iris_task_evaluation", "Measure task utility on Iris"),
    "iris-progress": ("experiments.iris_task_intermediate", "analyze_iris_task_intermediate", "Analyze completed Iris task checkpoints"),
    "quality": ("experiments.explanation_quality.runner", "run_explanation_quality", "Run the Iris quality study (use --no-llm for offline runs)"),
    "analyze-quality": ("experiments.dialogue_quality_analysis.analysis", "analyze_dialogue_quality", "Analyze recorded quality events"),
    "llm-study": ("experiments.iris_llm.runner", "run_iris_llm_study", "Matched LLM recipients (API)"),
    "llm-policy": ("experiments.iris_llm_policy.runner", "run_iris_llm_policy_comparison", "Matched selector comparison (API)"),
    "attainability": ("experiments.attainability.attainability", "run_attainability", "Check goal attainability"),
    "dialogue-evaluation": ("experiments.diagnostics.dialogue_evaluation", "run_dialogue_evaluation", "Run matched dialogue diagnostics"),
    "eum-structure": ("experiments.diagnostics.eum_structure", "run_eum_structure", "Generate or verify EUM structures"),
    "eum-scalability": ("experiments.diagnostics.eum_scalability", "run_eum_scalability", "Benchmark EUM evaluation"),
    "evidence": ("experiments.attainability.evidence_acquisition", "run_evidence_acquisition", "Study knowledge demonstrations"),
    "legacy-temporal": ("experiments.legacy.temporal_experiment", "run_temporal_experiment", "Original temporal dependency study"),
    "legacy-iris": ("experiments.legacy.iris_experiment", "run_iris_demo", "Original Iris demonstration"),
    "legacy-llm": ("experiments.iris.iris_task_llm", "run_iris_llm_evaluation", "Original list-format recipient pilot (API)"),
    "legacy-llm-keyed": ("experiments.iris_llm.keyed", "run_iris_llm_evaluation_keyed", "Keyed recipient pilot (API)"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print("Usage: python run_experiments.py COMMAND [options]\n"
              "Use COMMAND --help for its options. With no command, run the offline pilot.\n")
        for name, (_, _, description) in COMMANDS.items():
            print(f"  {name:23}{description}")
        return
    # Retain run_experiments.py --plan/--verify/--output and no-argument use.
    command = args.pop(0) if args and not args[0].startswith("-") else "pilot"
    if command not in COMMANDS:
        argparse.ArgumentParser().error(f"Unknown experiment {command!r}. Use --help to list commands.")
    module, _, _ = COMMANDS[command]
    if command in {"iris", "iris-tasks"}:
        freeze_support()
    previous = sys.argv
    try:
        # Some original main() functions parse sys.argv without an argv argument.
        sys.argv = [f"{previous[0]} {command}", *args]
        import_module(module).main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
