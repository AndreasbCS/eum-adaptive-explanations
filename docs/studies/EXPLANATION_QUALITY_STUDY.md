# User-specific explanation quality study

This is an isolated, additive experiment; existing production dialogue, formal
framework, application UI, QBAF semantics, scenarios, and prior experiments are
unchanged. The project already needs the Iris task experiment, matched LLM study
and grounded LLM policy comparison extensions. Run from the project root using
the same environment as those experiments (numpy, pandas, matplotlib,
scikit-learn, pydantic >=2, openai for the LLM arm; exact Shapley requires no SHAP
package). No new third-party dependencies.

## Run

A free, offline pilot (15 held-out cases, one profile, five policies, both
feedback conditions; 150 dialogues):

    python run_experiments.py quality --mode smoke --no-llm --output results/explanation_quality/smoke

Recommended overnight study (150 distinct out-of-fold Iris rows × 4 synthetic
profiles × 6 policies × 2 feedback conditions = 7,200 planned dialogues;
maximum 48 formal moves per dialogue):

    python run_experiments.py quality --mode overnight --profiles 4 --budget 48 --model gpt-4.1-mini-2025-04-14 --max-api-calls 20000 --soft-usd-stop 15 --max-hours 9 --output results/explanation_quality/overnight

The same commands work in Spyder with runfile and wdir set to the project root.
API credentials are read from OPENAI_API_KEY or the existing private
~/.adaptive-explanations/openai.json configuration; never written to results.
The API cap counts attempted requests, including failures, cumulatively across
resumes. The USD soft stop uses the previous matched study's pinned per-million
token rates (0.40 uncached input, 0.10 cached input, 1.60 output); it excludes
unknown usage, taxes, and other fees and is not a hard billing guarantee. The
budget is checked before each new live API call and each trial. An in-progress
request may finish after the wall-time limit; no background requests are issued.
The actual number of calls depends on the selected moves. The previous stored
LLM policy study averaged approximately 9.93 selector calls and USD 0.01194
selector-only cost per dialogue. At 1,200 LLM-selector trials, this would be
about 11,900 calls and USD 14.33 at those historical rates, not a quote or a
guarantee. Here recipients and grading are computational, so there are no
LLM-recipient or evaluator calls. For more profiles use --profiles 8 and a
different output directory (14,400 trials); budget and model are frozen in a
study plan. Offline-only full study: use --no-llm and a separate output directory.

## Resume, interrupt and analyze

Each complete trial is atomically saved and hashed. The next case begins only
after every profile × policy × feedback condition for the current case is
committed. The run order interleaves folds and species (each completed round
of 15 cases contains each fold/species stratum). A complete-case marker binds
the plan, case bank and every trial checksum. The case is the analysis unit; the
incomplete case is excluded until all its trials finish. Failures and formal
aborts in complete blocks remain included, not deleted.

Interrupt in Spyder (interrupt kernel) or reach an API/cost/time limit; complete
cases and completed trials in the partial case are retained. Rerun the same
command/output directory to resume, with larger caps if desired. Completed
trials are skipped. Receipts for an interrupted LLM trial are reused for the
same trial only; unknown/failed request attempts are counted. The source and
runtime fingerprint and design must match exactly. If a Python process was
forcibly killed, confirm it is stopped before deleting the study's .run.lock
file. Do not remove the case data, plan, API ledger, or receipts. A corrupt file
fails closed instead of being silently discarded.

Analyze a partial or completed study without API calls:

    python run_experiments.py quality --analyze-only results/explanation_quality/overnight

This writes a timestamped analysis subdirectory. Upload its
explanation_quality_results.zip for plotting/analysis. It contains exact
actual per-move metrics, terminal profile data, case task banks and profile
specifications, curves, paired comparisons, CSVs, PNGs, vector PDFs, plan and
case commit hashes. It is not a resume archive; keep the original cases/
directory, receipts/, API ledger, plan and provenance locally. Every completed
trial also has the formal move sequence, observations, would-be binary
feedback, public prior facts, and exact independent task marks, in its
case/profile/policy__condition.json.gz. The prefix table records one actual
row at t=0 and after each formal move; budget curves hold terminal values
fixed rather than imputing successful completion.

## Design

All policies run against the same finite scenario, XAI operation results,
requested-topic goal set, maximum formal move budget, and maximum two
assessments per item. The original protocol/eligibility and DF-QuAD semantics
are used. Adaptive is the existing full PEN/NEP user-model strategy, instantiated
with completeness over the profile's declared relevant topics. Non-EUM
controls use common requested-topic coverage, never the adaptive threshold.
Their EUM is shadow bookkeeping for engine verification only; their decisions
do not read strengths. Formal success is therefore recorded only for Adaptive.

* Adaptive: full EUM plus existing corrective strategy.
* Static: one initial presentation per requested topic, no checks.
* Fixed single-pass: one scheduled assessment per item, no corrective retry.
* EWMA: numeric exponentially weighted feedback, with threshold stopping.
* Check-and-retry (previously reactive): checks each scheduled item and repairs
  and retries after a negative response, within the attempt cap; no explicit
  EUM state is used for scheduling.
* LLM selector: same original grounded public-bank LLM selector and prompt;
  deterministic pending request responses, structured legal move choices.
  No EUM, private answer bank, learner state or gold labels enter its prompt.
  This compares selection policies, not free-form LLM explanation generation.

Every case has a predeclared deterministic stratified profile design. Each
profile varies acquisition probability (0.20–0.85), confirmation noise (0–0.25),
prior exposure (0–0.75) and scope (focused one topic, selective roughly half,
or broad all). Latin strata with deterministic jitter are paired across policies.
Topic priority is randomised independently of scores; descending positive rank
weights specify simulated user importance. Requested topics are publicly opened
in this order. Half the profiles in expectation also have a predeclared ASK
to revisit an already-open topic before subsequent checks. Not-requested topics
are not opened. These are simulated explicit goals and a fixed scripted
request schedule, not unrestricted changing-goal dialogue or evidence of
human preferences. The internal EUM does not see prior facts or simulator
parameters; it receives only the ordinary dialogue observations.

A recipient's prior map is generated by retaining independently sampled facts
from the declared grounded public material before the dialogue. Subsequent
learning is keyed to fact and exposure ordinal; feedback noise is keyed to
question and assessment ordinal, not policy or condition. The recipient
never receives the private bank or gold answers. The grader independently
tests retained public facts, including transfer tasks. Its results cannot
enter a selection decision. Informative feedback supplies the noisy yes/no
answer. Withheld feedback computes the same would-be answer, then emits
the neutral public utterance "No assessment feedback is available." (legal
experiment vocabulary, no new observation type; no PU/NU). Requests and
prior states are unchanged. This measures the effect of informative versus
unavailable assessments, not the effect of disabling all dialogue adaptation.
Feedback withholding can cause longer or repeated presentations, so report
utility at shared move/presentation budgets, not only terminal utility.

## Metrics

For topic c, q_c(t) is the independent proportion of correct external tasks
in that topic (abstentions are wrong), after actual prefix t. With positive
predeclared user weights w_c and relevant set C_u, the primary context utility
is sum(w_c q_c)/sum(w_c). The primary endpoint is its uniform area under
the move-budget curve, mean of Q_ctx(t) for t=1..B, carrying terminal values
forward. Context gain subtracts the identical pre-dialogue score. Worst-topic
score is min(q_c) over C_u; all_requested_80 is one iff each q_c>=0.8. The
all-task and independent transfer scores remain separate. No EUM strengths
appear in these evaluations.

Topic coverage is |covered requested topics|/|requested topics|; a topic is
covered only by a matching complete grounded PRESENT. Topic CSR is the
number of wanted topics covered plus omitted topics not covered, divided
by all declared topics. This is a **topic-tag** adaptation of Chen et al.
(2020)'s concept-level feedback satisfaction measure, not their original
semantic metric. Unopened-topic avoidance is partly enforced by the protocol;
reference presentations can convey facts relating to other topics. Do not
claim a demonstrated ability to remove unwanted concepts. Request fulfilment
counts planned OPEN and ASK episodes separately, requiring the corresponding
immediate grounded PRESENT (a CLARIFY-only response does not count), including
unfulfilled requests in the fixed denominator. This may saturate because the
protocol and grounded bank enforce same-topic responsiveness. A measure
with no policy variation should not be portrayed as discriminating.

Human Feedback Impact proxy = paired informative-minus-withheld context utility
at each budget, and paired gain/AUC at termination. Difference-in-differences
compares that effect across policies. No human feedback or comprehension
claim: computational learner parameters are stipulated. Static and fixed
single-pass are expected negative controls for response-dependent learning.

Need-targeting is conditional on discretionary PRESENTs (not pending requests)
with independently assessed nonzero need. For the selected topic, divide
w_c (1-q_c) by the maximum over currently open requested topics of w_d (1-q_d),
using the pre-move scores; average over qualifying presentations. Undefined
if none qualify, never assigned zero. "Unneeded" means topic already has a
perfect external task score before the presentation; this is a proxy for
redundancy, not evidence that the user never benefits from repetition.

Prior compatibility is number of matching presented facts among overlaps
with the prior fact map, divided by those overlaps. It is undefined when
there is no overlap. Since the bank is faithful and prior facts are seeded
from that bank, conflicts should be zero by design. This is a diagnostic
of compatibility, NOT an independent measure of human belief agreement or
domain coherence. No annotated expert coherence judgments or actionability
costs are provided by Iris; do not fabricate them. Formal faithfulness and
protocol validity are audited on all runs; sampled first profile/case
graph audits check original induced models and the exhaustive adaptive selector.

## Outputs and statistical interpretation

Actual prefix CSV: per case/profile/policy/condition/move; all metric values,
task marks, per-topic scores, request and assessment counters, and dialogue
API usage. The complete task bank and profile definitions accompany it.
Budget curves: each formal move from 0 to B, or each actual presentation
checkpoint (immediately after the kth presentation; carry terminal forward if
fewer presentations). Terminal/AUC summary, paired effects, feedback-impact
curves, paired differences of feedback impact, recipient parameter sensitivity
(12 prespecified equal-width bins; exact unbinned profile values retained),
goal-style summary and status counts. Plot intervals are pointwise 95%
nonparametric bootstrap percentiles, resampling distinct original Iris
cases and averaging available profiles within each case (2,000 replicates).
The partial dataset is descriptive and conditional on committed case strata.
No individual dialogue is treated as an independent human subject. No
confirmatory p-values or claims about a population of LLMs.

References: Nauta et al. (2023), ACM Computing Surveys, Co-12 §§6.10–6.12;
Chen et al. (2020), Towards Explainable Conversational Recommendation,
IJCAI, 2994–3000, doi:10.24963/ijcai.2020/414. The above utility, budget,
need-targeting, and task-conditioned measures are operationalisations for
this experiment, not formulas attributed to Nauta et al.

## Historical validation

* Four new automated tests passed, including profile reproducibility, paired
  prior/feedback states, static invariance, budget carry-forward, mock structured
  API cutoff/resume, complete-case-only analysis and tamper rejection.
* Existing Iris task evaluation (10 tests) and LLM policy comparison (3 tests)
  passed. The complete project test suite was not rerun.
* Actual engine validation: 15 held-out cases across all fold/species strata,
  four profiles, five offline policies, both feedback conditions, 600
  completed matched trials; every prefix passed formal validity/faithfulness.
  These were development validation runs, not evidence for the overnight study.
* No live API calls were made; the LLM selector integration was tested with
  the structured response mock.
