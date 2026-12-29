# Verified experimental analysis

## Dependencies

Use `requirements-dev.txt` from the repository root. This offline analysis reads verified experimental archives without modifying raw records. Matplotlib is required for figures.

## Run in Spyder

Analyze the newest complete experiment archive (no server or API needed):

```python
runfile("/path/to/adaptive-explanations/run_experiments.py", args="analyze")
```

For reproducible selection, name a particular raw archive (replace the
timestamp with the one printed by the experiment runner):

```python
runfile(
    "/path/to/adaptive-explanations/run_experiments.py",
    args="analyze --experiment results/experiments/20261222T204820715348Z",
    wdir="/path/to/adaptive-explanations"
)
```

Equivalent shell command:
`python run_experiments.py analyze --experiment results/experiments/<timestamp>`.
By default, the output directory is
`results/analysis/<experiment-directory>/<UTC-analysis-timestamp>/`.
A new directory is required; existing output is never overwritten.

Optional arguments:

- `--output PATH`: choose a new analysis directory outside the raw archive.
- `--factor observation_model`: restrict comparisons to one factor; repeat
  the option for multiple factors. By default all supported factors are tested
  for exact matches, not statistical significance.
- `--no-plots`: produce tabular output without importing Matplotlib.
- `--max-plots N`: limit total figures (default 8, range 0–64). All tables
  remain complete. When numeric sweeps exist, the figure selection reserves
  space for sweeps and trajectories; use the figure index to identify them.

## Analysis contract

1. Revalidate the source archive using the existing full independent audit and
   replay verifier. Refuse incomplete or invalid archives, mismatching runtime/
   source versions, or changed run hashes. No OpenAI calls are performed.
2. Select one representative per resolved configuration. Technical reruns
   must agree on canonical formal trace, metrics, operation evidence and
   provenance; otherwise stop. Execution durations are intentionally excluded
   from this equivalence criterion and from the effect analysis.
3. Compute every pair of actual levels of each factor within each context
   stratum. A stratum fixes *all* other config fields, including scenario,
   scripted response profile, strategy, remaining EUM parameters, and backend
   choices. No result from another stratum is treated as a matched control.
4. Calculate signed differences B − A. Numeric levels are ordered exactly
   using rational arithmetic; categorical order is documented in the code.
   Report successes, aborts and other terminal outcomes together. Report
   effort among successful dialogues separately (both must have succeeded).
   A missing endpoint or an inapplicable metric remains missing, not zero.
5. Extract K, U and N strengths directly at the initial state and every
   actual formal move. No interpolation, padding or invented continuation
   of aborted traces. Topic-level recovery crossing is applicable only after
   a negative observation in that topic.
6. For numeric parameters, form matched sweeps with all other resolved
   settings fixed. Export data for every sweep, render a bounded subset of
   figures, and record which comparisons were rendered.

## Outputs

| File | Meaning |
| --- | --- |
| `summary.json` | Counts, match coverage and source verification status. |
| `analysis_manifest.json` | Input manifest/run digests, replay report, analysis implementation hashes, output file hashes, status and analysis options. |
| `cells.csv` | One row per resolved configuration; all trial IDs and number of technical reruns. |
| `matched_pairs.csv` | Pair identities, complete matched context, outcome and effort differences. |
| `trial_contrasts.csv` | Long-form trial-level measures and exact signed differences. |
| `topic_contrasts.csv` | Topic-specific matched measures and differences; undefined endpoints are empty. |
| `strength_trajectories.csv` | Each recorded move, role, topic, exact and floating strengths, observations and threshold. |
| `parameter_sensitivity.csv` | Matched numeric sweeps, final understanding and outcome per topic and cell. |
| `outcomes.tex`, `matched_contrasts.tex` | Editable LaTeX longtable fragments; full context and IDs are available in CSV. |
| `figure_index.json` | Figure IDs, contexts, compared cells and figure file paths. |
| `figures/*.pdf`, `figures/*.svg` | Vector renderings of selected matched trajectories and parameter sweeps. |

For LaTeX, load `\usepackage{booktabs,longtable}` and
`\input{path/to/outcomes.tex}` or `\input{path/to/matched_contrasts.tex}`
outside other floats; adapt widths to your conference's page layout.
The fragments were generated and inspected, but not compiled locally because
the LaTeX format files were unavailable. For two-column layouts, consider
a one-column appendix or reformatted compact tables.
Import PDF figures using `graphicx`; SVG can be edited in a vector editor.

## Validation

Run `python -m unittest tests.research.test_experiment_analysis -v` for the
analysis checks or `python run_tests.py --suite research` for the complete research suite.
Use the runtime and source versions recorded in the experiment when replaying an archive.

## Interpretation

The pilot uses a deterministic scripted user, two scenarios, two user profiles,
and two dependency profiles. Under the positive script both dependency
profiles succeed in 13 moves per scenario. Under the negative-then-positive
script, the minimal dependency profile aborts at 14 moves, while the combined
PEN/NEP profile succeeds at 23. The 9 extra moves are an all-outcomes difference,
not a comparison of efficiency conditional on success. No NEP relation is
activated in that pilot, so it cannot isolate an NEP effect.

The sensitivity plan varies threshold, initial knowledge, and positive
observation weight. The analysis reports matched conditional comparisons,
not a general estimate of performance for other parameter values. The observed
outcome counts are not statistical estimates of human success probabilities.
Scripted response patterns, model-derived EUM strengths, and formal audit
results do not establish human comprehension, usability or comparative
effectiveness. No hypothesis tests, confidence intervals, or participant-
level inferences are produced. Human studies and independently annotated
natural-language grounding/extraction evaluation remain separate tasks.
