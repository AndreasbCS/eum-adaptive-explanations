# Development

Keep the formal protocol, EUM dependencies, scoring semantics and replay contracts explicit. Treat the research code as a reproducible reference implementation, not a production chatbot.

## Environment

Use Python 3.12 in a virtual environment and run commands from the repository root. Install dependencies with:

```bash
python -m pip install -r requirements-dev.txt
```

The formal core is standard-library based. The integration and research suites require the demo and analysis dependencies; external SHAP, QBAF-Py and OpenAI are optional. UI tests require Node.js (no npm packages). Do not use a live API key for automated tests.

## Regression suites

| Suite | Coverage |
| --- | --- |
| `core` | QBAF semantics, EUM conformance and temporal dependencies, logic, protocol, criteria, engine, bounded model checking and terminology compatibility |
| `integration` | Scenario specifications, synthetic and Iris applications, XAI operation and evidence registries, trace/replay and HTTP endpoints |
| `conversation` | Natural-language routing, clarification, evidence review, observation extraction, request interruptions, topic strategy and focused assessment; historical policy compatibility |
| `research` | Factorial design, verified experiment execution, diagnostics, scalability, ablation, Iris and explanation-quality pipelines and analysis |
| `ui` | Session setup, workspace interaction and historical EUM rendering; simulated DOM with real local HTTP fixtures, rather than a live browser |

Use `python run_tests.py --suite NAME` during development, `python run_tests.py --ui` before submitting changes. The test runner accepts `--quiet`. Existing `python -m unittest discover -s tests -p "test*.py" -v` continues to run all Python suites. To target one module, use e.g. `python -m unittest tests.conversation.test_focused_assessment -v`.

Avoid deleting historical-policy regression tests solely because their policies are not the current browser default. They verify the ability to reproduce saved traces. Write new tests in the relevant suite and use small deterministic cases, mock LLMs and temporary directories. Do not commit generated fixtures, large experiment outputs or cached API responses.

## Choosing a package

Use the [component map](docs/developer/ARCHITECTURE.md#main-components) for runtime changes and the [research map](docs/RESEARCH.md#implementation-map) for studies. Import from the defining package. Keep the compatibility table for previously released names. Add a regression to the relevant suite and use an exported trace when changing a replay path. Keep version-specific classes independent. Register a profile in [the policy catalogue](adaptive_explanations/language/policies.py) and exercise it using [the live and replay tests](tests/conversation/test_policy_catalogue.py). Shared components affect every profile using them. Check archived traces as well as fresh sessions.

For a shared UI change, edit the relevant script in `adaptive_explanations/web/static/` and run `python run_tests.py --suite ui`. The [offline loader](tests/ui/page_scripts.cjs) evaluates the scripts referenced by the page in document order. Keep view-specific controls and session state in the page controllers.

## Adding research commands

Implement the study in an importable module with a `main()` function. Register its command name, module, compatibility stem and description in `run_experiments.COMMANDS`. Keep expensive work out of module import and use an explicit output directory for tests. The dispatcher imports the chosen module lazily, hands its parser the remaining arguments and restores `sys.argv` even if parsing fails. Use an importable worker target for multiprocessing.

Add a small deterministic regression, update the [command guide](docs/COMMANDS.md) and link the design from the [research guide](docs/RESEARCH.md). Do not regenerate the historical compatibility table simply to make a source mismatch disappear. Changing the shared launcher affects Iris provenance. Use a new run directory after implementation changes.

## Changes to formal behavior

Consult [the architecture](docs/developer/ARCHITECTURE.md) and [conformance notes](docs/developer/SPECIFICATION_AUDIT.md). A new scenario needs a declared topic/operation mapping, scoped evidence, a user observation rubric and a goal. A new interactive policy must preserve eligibility and replay semantics; version it explicitly if trace interpretation changes.

The replay and research verifiers deliberately hash source files. Do not change their historical fingerprints to make incompatible results appear valid. Source files and their paths used in provenance must remain stable for an existing run, and the repository's line-ending rules help preserve those bytes across operating systems. New policy versions and experiments should declare their provenance rather than overwrite existing outputs.

## Sharing and security

Review all staged files before pushing. Generated `results/`, private config, archives and caches are ignored. Keep original results separately for research reproducibility and deposit reviewed archival datasets in an appropriate research-data repository if sharing is intended. Use environment variables or the integrated launcher's private settings file for API credentials. Real user dialogues and API receipts require approval and privacy review before sharing.
