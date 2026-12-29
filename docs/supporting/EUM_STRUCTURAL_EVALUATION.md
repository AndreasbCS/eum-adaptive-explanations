# Generated-EUM structural evaluation

## Purpose and boundaries

This standalone study deliberately separates the EUM from the dialogue protocol,
assessment bank, explainer strategy, XAI computations and language model. It uses
`full_minimal_eum`, `UserModel.initial/apply/induce`, and `dfquad` exactly as used
by the existing implementation. No existing source, configuration, or test is
replaced. The only normative profile is `pen_nep`; the other three are dependency
ablations, not alternative formal definitions of an EUM. Some ablated induced
models satisfy all eight dependencies vacuously (e.g. no earlier opposite evidence).

An activation event is an artificial observation argument, not necessarily a
legal dialogue move. A prefix is the subset induced by all K/U/N arguments and
observations accumulated so far. The horizon is the number of available time
points in the **global** model, not the number of actual events. We never apply
DF-QuAD to inactive possible observations: they do not represent actual evidence.
The internal threshold diagnostic is not attainment of the formal dialogue goal,
nor an independent measure of human understanding. No inferential statistics
are appropriate for these deterministic response sequences.

## Run (Spyder or shell)

Install matplotlib if it is not already present (`%pip install matplotlib` in
Spyder; restart the kernel if needed). The script requires no API key, server,
model training, SHAP, or external QBAF dependency by default. From Spyder:

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="eum-structure", wdir=root)
```

Optional: additionally evaluate every induced graph with the independently
installed QBAF-Py extension and compare all strengths with the exact reference
absolute tolerance 1e-10. No fallback is allowed.

```python
runfile(root + "/run_experiments.py", args="eum-structure --qbaf-py", wdir=root)
```

The default plan is `configs/eum_studies/structural.json`. To use a different
plan, copy it and edit the values, then pass `--plan <path>`. Paths are resolved
by the project launcher; use `wdir=root` for a relative plan. A new timestamped
folder under `results/eum_structure/` is created for each run. `--output` changes
its parent; `--no-plots` skips matplotlib and makes the data-only study portable.

To verify a run, use the actual directory printed by the study:

```python
runfile(root + "/run_experiments.py",
        args='eum-structure --verify "results/eum_structure/<timestamp>"', wdir=root)
```

Verification re-generates the exact records using the recorded normalized plan,
compares them to the stored canonical JSON, verifies the source fingerprints,
and checks all recorded artifact SHA-256 values. Timings are intentionally excluded
from exact deterministic replay (saved timings are checksum-checked, not compared
against new timings). A recorded external-backend run requires QBAF-Py during
verification. Plot generation is not replayed; existing PNG/PDF bytes are verified.

## Default experiment design

All non-varied priors and weights are fixed: tau(K)=2/5, tau(U)=1/5, tau(N)=1/2;
request weight 4/5, positive/negative/demonstration weights 3/5; diagnostic
threshold 4/5. Every case is matched across the four profiles. No random sampling
or pseudo-replicates: every case is a named deterministic intervention. The default
design contains 392 cases, with every prefix (including the initial state) audited.

| Family | Controlled design | Cases across profiles |
|---|---|---:|
| `topics` | 1, 2, 5, 10, 20, 50, 100 topics; horizon 10; N,P,R,D on c001 | 28 |
| `horizon` | 1, 4, 10, 25, 50, 100 time points; 2 topics; P on c001 | 24 |
| `horizon_temporal` | 4, 10, 25, 50, 100 time points; 2 topics; N,P,R,D on c001 | 20 |
| `distribution` | 5 topics, horizon 25, 20 events; all on c001 vs round-robin | 8 |
| `history` | NPPP, PNNN, NPNPNP, PPPPPP, NNNNNN, RNDPPNPD | 24 |
| `weights` | NP and PN; positive and negative base weights independently in {0,.2,.4,.6,.8,1} | 288 |

P = positive, N = negative, R = request, D = demonstration. The distribution
study rotates event kind over each round-robin pass so all five topics receive one
observation of each kind in the default distributed condition. The local condition
receives exactly the same ordered sequence of 20 kinds on one topic. Custom values
may give unequal allocation if the event count does not fill the topic/kind cycle.
The weight matrix is a two-observation diagnostic, not yet a comprehensive
parameter-sensitivity or goal-attainability analysis. The configurable priors and
request/demonstration weights can be changed between recorded plans.

The graph size sweeps are one-factor-at-a-time, **not** the full Cartesian product
of 100 topics and 100 time points. Resource guards reject (rather than silently
truncate) >50,000 arguments, >200,000 relations, >24 activation events, or >12
positive/negative events on any one topic (exact arithmetic can grow rapidly).
Distribution scenarios allow 2–10 topics and at most 20 events. The default plan
uses only 4,300 global arguments and 20,604 relations at the respective largest
shapes. Timing records are descriptive only; no repeated/isolated scaling benchmark
is implied.

## Independent checks

For `c` topics and `h` available time points, total mappings and minimal edges give

- Arguments: `c(3+4h)`.
- KU and UN: `c` each; RN, PU, NU, DK: `ch` each.
- PEN and NEP (each when enabled): `ch(h−1)/2`.
- Full-profile attacks: `c + ch + ch(h−1)`; supports: `c + 3ch`.

Each generated graph and prefix is checked for its independent argument and
relation counts, declared profile, disjoint relations, acyclicity, minimality, and
absence of cross-topic edges. In each prefix the argument count is `3c + number
of activated observations` (initial state activates every K/U/N). The temporal
edge counts are obtained independently by enumerating actual ordered same-topic
opposite-evidence pairs. The graph-based result is checked against an independent
per-topic exact evaluator, including all observation arguments (not just K/U/N).
For the latter, later opposite observations attenuate earlier ones according to the
profile; all observation strengths are exact rational numbers. The scalar K,U,N
formulas use products of residual strengths without constructing any QBAF edges.

For example, without observations, K=.4, U=.52, N=.24 with the default priors.
With one positive and no other evidence, U=.808. With negative then positive,
U=.328 in the six-relation ablation and .616 with PEN. With positive then negative,
U=.328 without NEP and .1888 with NEP. The second positive after an initial negative
increases U to .8464 with PEN, whereas the six-relation ablation yields .4432.
Thus PEN enables evidence revision and NEP also permits revocation of earlier
positive evidence. Neither relation universally makes the score higher. The
alternating sequence can induce substantial oscillation, and a later negative can
undo threshold attainment. These are bounded mathematical cases, not measurements
of people or demonstrations of legal dialogue reachability.

Paired comparisons test that increasing global topic count/horizon leaves the
exact target-topic K/U/N values unchanged when its own observation prefix is held
fixed. Every unrelated topic in those sweeps is tested against its own initial
scores. These properties are specific to the inclusion-minimal model with no
inter-topic edges. Batch activation, sequential induction and re-application of the
same observations are also compared for exact equality. All finite audits fail
closed on a disagreement; no failing case is omitted from a success report.

## Output files

- `manifest.json`: exact plan, study/model source hashes, environment and external
  backend flag, record and output hashes.
- `records.json`: complete canonical data (exact rational strings).
- `cases.csv`: one row per resolved case, global graph counts and dependencies.
- `prefixes.csv`: one row per case and prefix, active counts, observation, every
  dependency count, mean/min U, threshold coverage, normative membership.
- `strengths.csv`: one row per topic per prefix with exact K/U/N.
- `observation_strengths.csv`: one row per active observation argument per prefix
  with original base and evolving strength (not deleted upon attack).
- `timings.csv`: separate global construction, induction and reference computation
  times, plus optional QBAF-Py maximum absolute score differences.
- `summary.json`: total checks and counts.
- `eum_structure_figures.pdf`: ten detailed vector figures in a single document.
- `figures/*.png`: the same figures at 210 dpi.

Join the CSVs on `case_id`; prefix-dependent data use `step` as a second key.
Case IDs derive from the complete resolved case, not the row order. Exact rational
strings can be converted to decimal with `float(Fraction(value))`. The plots
convert exact scores to floats for display only. All plotting axes and color scales
are explicit. Coincident curves are expected where profiles have identical results.

### Figures

1. Global argument and relation growth (log–log, separate topic/horizon sweeps).
2. Full-profile relation composition (absolute and proportional).
3. Active graph and temporal attack growth, local versus distributed evidence.
4. Six understanding trajectories across all four dependency profiles.
5. K/U/N trajectories for the mixed-evidence history.
6. Topic-level understanding trajectories under local/distributed evidence.
7. Coverage at theta and weakest-topic score (not formal dialogue goals).
8. Two-dimensional weight sensitivity by evidence order and dependency profile.
9. Matched final U differences relative to the six-relation ablation.
10. Heatmaps of earlier observation-argument strengths over alternating evidence.

## Tests

`tests/research/test_eum_structure.py` adds targeted conformance, hand-computed cases,
resource guards, balanced allocation, configuration and replay/tamper checks.
Run from a fresh Python process to avoid Spyder's module reload/enum identity
issues (the existing suite remains untouched):

```python
import subprocess, sys
root = "/path/to/adaptive-explanations"
process = subprocess.Popen([sys.executable, "-u", "-m", "unittest", "discover",
                            "-s", "tests", "-p", "test*.py", "-v"],
                           cwd=root, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="replace")
for line in process.stdout:
    print(line, end="")
assert process.wait() == 0
```
