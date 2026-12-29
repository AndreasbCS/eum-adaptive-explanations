# Adaptive Explanation Dialogues

This project implements a formal framework for adaptive explanation
dialogues in Explainable AI (XAI). An explainer agent maintains an
Explanation User Model (EUM) based on Quantitative Bipolar Argumentation
Frameworks (QBAFs) and adapts its explanation strategy according to
the user's estimated knowledge, understanding and information needs.

**[ The related paper is undergoing review (2027) ]**

The implementation includes:

- A formal dialogue engine and adaptive explanation strategies.
- An argumentation-based user model with incremental updates.
- Integration with XAI methods and large language models (LLMs).
- An interactive workspace displaying the conversation, formal
  dialogue moves and evolving user model.
- Automated verification, dialogue replay and experimental evaluation.

[Quick start](#quick-start) · [Architecture](#architecture) · [Optional integrations](#optional-integrations) · [Tests](#tests) · [Experiments](#research-and-reproduction) · [Developer guides](#developer-documentation)

## Quick start

Use Python 3.11 or later in a virtual environment. The reference demo runs locally without an API key, SHAP or QBAF-Py. Run the commands from the repository root. If you already have a server on port 8766, stop it with **Ctrl+C** in its server terminal first.

```bash
python -m pip install -e ".[demo]"
python run_app.py web --port 8766
```

Open the [combined workspace](http://127.0.0.1:8766/workspace). For the standalone views, use [chat](http://127.0.0.1:8766/) or the [inspector](http://127.0.0.1:8766/inspector).

### Try a six-move dialogue

1. Start **Machine-inspection prediction** in **Controlled dialogue** mode with the default strategy and observation model.
2. Select **Open topic: Feature attribution** and click **Choose**. The explainer computes the local attributions, presents them and asks which features contribute positively.
3. Choose **Both temperature and vibration.** Compare moves **4** and **5** in the formal dialogue. The positive observation raises the understanding strength from **0.520** to **0.808**, crossing the **0.800** threshold. At move **6** the explainer suggests exploring a counterfactual.
4. In the EUM panel, use **View → Save trace as JSON**. Use **View → Open saved trace…** and **View → Verify trace** to check the recorded dialogue offline.

These strengths are model estimates. They do not measure a person's comprehension directly.

## Architecture

![Interactive dialogue architecture. The FastAPI session layer connects the workspace to the formal engine and replay verifier. The engine validates moves, updates the EUM and evidence, and selects eligible explainer moves with the strategy. Dashed arrows show optional language processing.](docs/assets/architecture.svg)

The engine keeps a state **(D, M, K)** after each formal move. **D** is the ordered dialogue, **M** is the current EUM and **K** is the set of acquired evidence. Paths in the diagram are relative to [adaptive_explanations/](adaptive_explanations/).

- **Requests and feedback.** A user (UA) chooses a move or supplies text for interpretation. The engine checks the protocol, validates extracted observations and updates the EUM. The optional language adapter can propose moves and presentations. It cannot change argument strengths directly.
- **Move selection.** The interactive explainer (XA) gives a pending `OPEN` or `ASK` priority. It uses understanding to decide when to continue a topic and need to rank unresolved open topics when it resumes them.
- **Evidence.** A `COMPUTE` move adds the operation's scoped results to **K**. Natural conversation computes results on demand. Controlled scenarios can prepare results at setup. A `PRESENT` move must satisfy the evidence and protocol checks.
- **Replay.** The API exports a trace with the policy, observations, evidence and strengths. Verification reconstructs the dialogue in a fresh engine using recorded language decisions, without a new model call.

[Component map and turn sequence](docs/developer/ARCHITECTURE.md) · [Replay contract](docs/developer/REPLAY_VERIFICATION.md) · [Editable SVG](docs/assets/architecture.svg)

## Optional integrations

| Component | Setup |
| --- | --- |
| OpenAI | Install with `python -m pip install -e ".[demo,openai]"`. Set `OPENAI_API_KEY` and `OPENAI_MODEL` in the server environment. Select **Natural conversation** for generated replies or enable interpretation in the advanced controlled settings. |
| SHAP | Install with `python -m pip install -e ".[shap]"`. The TreeExplainer adapter checks its results against exact interventional Shapley values. |
| QBAF-Py | Install [Quantitative-Bipolar-Argumentation](https://github.com/TimKam/Quantitative-Bipolar-Argumentation) separately. The adapter uses `DFQuAD_model`. A previously used revision is `75fa7f25f037eb0bf78dfbc4d74efc00e5fdb421`. Building the C extension on Windows may require Microsoft C++ Build Tools. |
| Research tools | Install with `python -m pip install -r requirements-dev.txt` for the demo, pandas, matplotlib and SciPy. |

### Integrated launcher

Running `run_app.py` without arguments selects **both SHAP and QBAF-Py**. Install both before starting. OpenAI is optional. Stop any previous server with **Ctrl+C** in its server terminal first.

```bash
python run_app.py
```

The integrated launcher uses port 8766 and opens a separate server console on Windows. It can store OpenAI settings in `~/.adaptive-explanations/openai.json` outside the repository. Set `ADAPTIVE_EXPLANATIONS_BUDGET` to change the integrated launcher's default budget of 24 formal moves.

**Privacy and scope.** The development server runs locally without authentication. OpenAI features send selected utterances, dialogue context and, for natural conversation, relevant computed evidence to the API. Generated language can contain errors even after evidence review. Keep credentials and private dialogue traces out of version control.

## Command-line examples

```bash
# Deterministic reference dialogue (no API calls)
python -m adaptive_explanations demo --trace results/demo_trace.json
python -m adaptive_explanations replay results/demo_trace.json

# Bounded formal-protocol check
python -m adaptive_explanations verify --budget 6

# Controlled terminal dialogue
python -m adaptive_explanations chat
```

The same arguments work with `python run_app.py`. See [commands and migration](docs/COMMANDS.md) for Spyder examples and optional support for old filenames.

## Tests

```bash
python -m pip install -r requirements-dev.txt

python run_tests.py                 # all Python regression tests
python run_tests.py --suite core
python run_tests.py --suite integration
python run_tests.py --suite conversation
python run_tests.py --suite research

python run_tests.py --suite ui      # Node.js required
python run_tests.py --ui            # all Python tests and UI tests
```

You can also use standard `unittest` discovery.

```bash
python -m unittest discover -s tests -p "test*.py" -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the suite boundaries and development workflow. Tests use mock language-model clients and do not require live OpenAI credentials. Optional integration tests skip if the relevant backend is unavailable. GitHub Actions is configured to run Python and simulated-DOM interface checks on push and pull request.

## Research and reproduction

The [eight-trial pilot](configs/experiments/pilot.json) crosses two scenarios, two feedback scripts and two EUM dependency profiles. It tests behaviour under simulated feedback. The [research guide](docs/RESEARCH.md) covers ablations, runtime studies and explanation-quality measures.

```bash
python run_experiments.py pilot --output results/experiments/pilot
python run_experiments.py --verify results/experiments/pilot
python run_experiments.py analyze --experiment results/experiments/pilot
```

Choose an unused output directory. Verification checks source provenance and runtime versions. Read the [compatibility notes](docs/COMMANDS.md#resuming-prior-runs) before resuming older runs.


## Experimental results and reproducibility

[Experimental data, figures and analyses](docs/studies/paper-2027/README.md)
are available for the two experiments reported in our 2027 paper
(currently under review).

- **Goal attainment and scalability.** Computational performance,
  goal attainability, and ablations of EUM dependencies and
  explanation strategies.
- **Explanation quality.** Evaluation of six explanation strategies
  across 7,200 simulated dialogues on the Iris dataset, using
  measures of context, controllability and coherence.

To reproduce the reported figures and tables from the archived
experimental data, run:

```bash
python -m experiments.paper-2027 --recompose
```

No API credentials are required.

For instructions on rerunning the experiments, see:
- [Dialogue ablations](docs/studies/DIALOGUE_ABLATIONS.md) – EUM dependencies, strategies and scalability.
- [Ablation comparisons](docs/studies/DIALOGUE_ABLATION_COMPARISON.md) – Matched comparisons and parameter sensitivity.
- [Explanation quality study](docs/studies/EXPLANATION_QUALITY_STUDY.md) – Strategy evaluation using the Iris dataset.
- [Dialogue quality analysis](docs/studies/DIALOGUE_QUALITY_ANALYSIS.md) – Controllability and coherence-related metrics.

## Repository layout

```text
adaptive-explanations/
  adaptive_explanations/
    core/                     Dialogue, engine, logic, EUM and criteria
    strategies/               Topic selection and interactive assessment
    language/                 Policy catalogue, grounding, routing and generation
    xai/                      Prediction, explanation methods and evidence
    scenarios/                Factory, registry and versioned specifications
    replay/                   Trace export, reconstruction and verification
    web/                      FastAPI, shared chat and EUM rendering, browser views
    compatibility/            Legacy imports and source fingerprint checks
  experiments/                Study runners and analyses by research area
  configs/                    Versioned experimental designs
  tests/
    core/                     Formal model and engine
    integration/              Application, operations, replay and HTTP API
    conversation/             Language routing and interactive strategy policies
    research/                 Experiment, ablation and analysis reproducibility
    ui/                       Offline JavaScript UI contracts
    fixtures/                 Small regression fixtures
  docs/                       Commands, research index and validation
    assets/                   Editable architecture diagram
    developer/                Architecture, semantics and replay
    studies/                  Main experimental designs
    supporting/               Diagnostic and analysis guides
    legacy/                   Historical designs and earlier pilots
  .github/workflows/          Automated offline regression
  run_app.py                  Integrated server and application commands
  run_experiments.py          Study and analysis commands
  run_tests.py                Named test-suite runner
  pyproject.toml              Package and optional dependency declarations
  requirements-dev.txt        Development and research dependencies
```

## Developer documentation

- [Validation results and reproduction commands](docs/VALIDATION.md)
- [System architecture](docs/developer/ARCHITECTURE.md)
- [Scenario specification and extension](docs/developer/SCENARIO_ARCHITECTURE.md)
- [Operations and formal evidence](docs/developer/OPERATION_EVIDENCE_ARCHITECTURE.md)
- [Formal conformance and limitations](docs/developer/SPECIFICATION_AUDIT.md)
- [Interactive assessment strategy](docs/developer/FOCUSED_ASSESSMENT_STRATEGY.md)
- [Trace and replay verification](docs/developer/REPLAY_VERIFICATION.md)
- [Experimental evaluation and reproducibility](docs/RESEARCH.md)

## Updating an existing installation

Use a fresh directory so older modules cannot shadow the current packages. Keep results and private settings separate. Reinstall editable packages from the new checkout, restart the Python kernel and reload the browser tab. See [import compatibility](docs/developer/ARCHITECTURE.md#python-imports) and [launcher migration](docs/COMMANDS.md).

