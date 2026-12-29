"""Repeat the actual-trajectory timing benchmark for an existing study."""
import argparse
from pathlib import Path
from experiments.ablation.dialogue_ablation_runtime import benchmark
from experiments.ablation.dialogue_ablation_strengths import diagnostics
from experiments.ablation.dialogue_ablation_plots import plot

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    benchmark(args.results)
    if not (args.results/'strength_reversal_magnitude.csv').exists():
        diagnostics(args.results)
    plot(args.results)
