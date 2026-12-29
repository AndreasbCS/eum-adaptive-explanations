# Dense generated-EUM runtime evaluation

## Scope

Additive study of the existing EUM implementation. Requires the preceding generated-EUM
structural study (imports its independent oracle and helpers). No existing source,
configurations, strategies, or replay fingerprints are changed. This measures the
runtime of *this implementation*, not an inherent lower bound on DF-QuAD algorithms.
No LLM, XAI, policy, actual dialogue, human understanding, or memory benchmarks are included.

## Run

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="eum-scalability", wdir=root)
```

Optional: benchmark and check the separately installed QBAF-Py backend too:

```python
runfile(root + "/run_experiments.py", args="eum-scalability --qbaf-py", wdir=root)
```

`--repetitions 7` provides more repeated timing measurements; 3 is the default.
`--plan configs/eum_studies/scalability.json` is implicit. Copy and edit the plan
then pass `--plan <path>` to change the limits. The plan supports every integer
size up to 200 topics and 240 horizon/activation steps, subject to resource guards
from the structural study. Increasing all axes simultaneously may be expensive;
there is no silent truncation. `--no-plots` skips plotting. Matplotlib is required
for figures. No server/API credentials are needed. Output is a new UTC-stamped
folder under `results/eum_scalability` (change with `--output`).

## Default design and measurement methodology

Two matched dependency profiles: six original relations and all eight relations.
Fixed default priors and weights: K=.4, U=.2, N=.5, request=.8, all other observations=.6.

| Family | Dense axis | Other experimental variables held fixed |
|---|---|---|
| Topics | Every integer 1–100 | Horizon 8; four active evidence arguments per topic |
| Horizon | Every integer 4–120 | One topic; exactly four activated evidence arguments |
| Prefix | Every integer 0–120 | One topic; global horizon fixed at 120; positive-only stream and N-block followed by P-block |

Topic and horizon sweeps use synthetic induced subsets of the EUM, not legal
dialogue trajectories. Topic sweep activates N,P,R,D at times 1–4 on each topic;
these observations may share time indices across topics. Horizon sweep preserves
the same four observations on the first topic, so active graph size is fixed
while global graph size changes. For each size, time fresh construction,
initialization, one observation application and strength evaluation separately;
preparation of the previous state is excluded from the application timing.
Prefix sweep starts with all K/U/N arguments and adds exactly one new observation
per prefix. The block stream has 60 N then 60 P, not alternating. This controls dense
opposite-evidence relations without the potentially explosive rational denominator
growth of long alternating histories. Previous six-observation alternating plots
remain valid, but no claim about long alternating performance is made here.

The default produces 918 distinct points (200 topic, 234 horizon, 484 prefix),
with 2,754 technical state measurements. One timed pass of each phase per
repetition using `perf_counter_ns`, converted to milliseconds, with 3 complete
repetitions. A small warm-up precedes measurement; size direction and profile order
reverse on even repetitions to partially reduce drift. Disk I/O, plotting, oracle
validation and previous-state setup are outside each timed phase. The measured
phases include intrinsic allocations, checking and Python overhead of the called
implementation. Initialization includes cold global dependency-cache computation;
application uses a global model whose dependency cache has been initialized.
Reference DF-QuAD includes its topological ordering and exact Fraction operations.
The optional C extension measurement includes the **whole** adapter (sort, validation,
framework construction and evaluation), not a claim about C-kernel complexity.
The update+reference phase sums two measurements from the same technical repetition;
not a single direct end-to-end dialogue timer. Raw timing samples are retained.
Medians and inclusive quartiles are descriptive summaries, not confidence intervals.
No controlled CPU affinity, hardware counter, frequency, GC or operating system
isolation is enforced. Absolute timings depend on the machine.

Every measured state is audited against independently computed graph counts and
exact strengths. Across repetitions the shape and hash of the full exact strength
vector must coincide (hashing integer bytes avoids decimal conversion limits).
If QBAF-Py is selected, all strength values are compared to reference within
absolute tolerance 1e-10. No fallback is allowed. A mismatch fails the run.

## Analytical structural time complexity of the existing implementation

Assume expected constant-time hash/set operations, fixed label and score operation
costs for graph analysis. These assumptions deliberately separate graph traversal
complexity from bit complexity. Let Vg/Eg denote global argument/relation counts,
Va/Ea the currently induced counts, c topics and h available time points.

- Global arguments: Vg = c(3+4h). Full eight-relation model: Eg = c(h^2+3h+2).
  Six relations: Eg = c(2+4h). The **existing constructor** enumerates every same-topic
  positive/negative time pair (including these candidates in ablations) before
  selecting edges. Its expected structural workload is Theta(c h^2) for *all*
  profiles. A different specialized constructor could avoid these candidates for
  the six-relation ablation. This is not a necessary complexity of the EUM definition.
- `initial` includes cold construction of the global dependency cache, hence
  O(c h^2) structural work. `apply` on a warmed global model checks conformity,
  re-induces the previous graph and induces the new graph by scanning maps/edges
  of the global graph. Expected structural work Theta(Vg+Eg) per application for
  these models (the enabled/disabled dependency membership/set operations are
  bounded by these scans for the selected profiles). It does not update just the
  incident edges. With the full profile this is Theta(c h^2); with six relations
  and a warmed cache, Theta(c h). The global cache still retains temporal candidate
  sets even for ablations. These are structural, not measured memory claims.
- For a general acyclic induced graph, `topological_order()` repeatedly scans
  relations; L topological waves cost O(L(Va+Ea)+Va log Va), since roots are sorted.
  The existing `dfquad` implementation then scans attacks and supports separately
  for *each* argument: Theta(Va Ea) edge inspections. For these generated graphs
  Ea >= (2/3)Va, so the structural evaluation work is Theta(Va Ea) with fixed-cost
  arithmetic. An optimized DAG implementation with adjacency lists and a linear
  topological sort could achieve O(Va+Ea) fixed-cost arithmetic; this benchmark
  measures neither such an optimized implementation nor only the C evaluation kernel.
- With m active observations, Va = 3c+m and Ea = 2c+m+temporal edges. Temporal pairs
  are bounded by sum_i p_i n_i (counts per topic); worst-case Theta(m^2) with one
  topic and balanced opposite evidence. At fixed c, evaluation structural work is
  Theta(m^2) in the positive-only stream and Theta(m^3) for dense balanced blocks.
  In the long prefix experiment the first half has no temporal edges; only the
  second half becomes dense. It is not a sequence of independently balanced
  graphs. Across m repeated evaluations, the corresponding structural upper orders
  are O(m^3) and O(m^4) at fixed c, plus m global update scans.
- Reference strength calculations operate on arbitrary-size rational numbers.
  Exact numerator and denominator sizes depend on weights and the attack DAG;
  arithmetic is **not** constant-time in general. Max denominator bit length is
  recorded as a directly inspectable proxy (not a complete arithmetic-cost model).
  Therefore the fixed-cost structural orders above are not unconditional wall-clock
  time bounds. Empirical log-log guides are anchored to the endpoint, not fitted
  or claimed as evidence of theoretical asymptotic complexity.

## Plots and outputs

Five detailed figures (PDF + individual 220 dpi PNGs, optional QBAF-Py panels):

1. Dense wall time vs topic count and horizon, one row per phase, IQR bands.
2. Log-log growth plots with explicit endpoint-scaled linear/quadratic guides.
3. Dense wall time at each successive observation, common y-scales per phase.
4. Active relation count, denominator bit length and U strength across prefixes.
5. Cumulative measured update and reference evaluation time across prefixes.

`timing_samples.csv` includes one row per measured state per repetition; missing
phases are blank (e.g. no application at prefix 0). `points.csv` has one row per
unique point, including sizes and exact strength hash. `timing_summary.csv` includes
one row per point/phase with median, inclusive quartiles and min/max. `summary.json`
reports counts, `manifest.json` records plan, environment, source and artifact hashes.
Timings are not byte reproducible; deterministic graph states are checked across
replications. The unchanged earlier structural study provides exact replay.

## Tests

Six new targeted tests: dense design and all repetitions, phase definitions,
block history, large rational digest, tamper detection of nonmatching point
records, and plan guard/external abstention. Run fresh as with the previous suite:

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
