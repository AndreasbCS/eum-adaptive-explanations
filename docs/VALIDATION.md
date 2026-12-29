# Repository validation

The comparison release is `adaptive-explanations-modular.zip`. The current release shares policy selection between live sessions and replay, composes conversation policies from reusable behaviours and shares browser rendering across views. It retains the three launchers, formal definitions and study plans. New natural-conversation records carry current source fingerprints. The [compatibility checks](developer/REPLAY_VERIFICATION.md#verification-contract) recognise specific earlier source maps.

## Local results

The Python and UI suites ran from a fresh archive extraction on Linux with Python 3.12.16 and Node.js 24.24.0. All executable files, assets, tests and configuration in the distributed archive matched the tested copy byte for byte.

| Check | Result |
| --- | --- |
| Python | 381 discovered in 283.668 seconds, 372 passed, 9 optional SHAP and QBAF-Py tests skipped, 0 failures or errors |
| UI contracts | All seven checks passed for setup, pending messages, workspace, historical EUM rendering and replay |
| Local HTTP | The three pages and their shared scripts matched the packaged files |
| Historical views | Across 16 saved traces, all 177 workspace and 177 inspector snapshots matched the comparison release, including EUMs and move details |
| Chat rendering | All 180 message combinations matched in each of the chat and workspace views |
| Module compatibility | All 85 former module paths imported. The four public packages also preserved their prior public exports |
| Installation | Built and installed a wheel into a separate directory. Checked the API, all three web views, the shared scripts, compatibility imports and formal fingerprint checks |
| Commands | All 24 study commands kept their long options. The optional generator restored 25 local entry points in a test copy. A two-worker Iris benchmark ran via the old launcher |
| Machine inspection | The 12-move demo produced the same trace and replayed exactly |
| Archived web sessions | Verified the previous controlled and natural-conversation traces offline (9 and 10 moves). The verifier rejected an edited fingerprint in each trace |
| Conversation policies | All 13 bundled versions replayed offline. New traces matched after excluding the source fingerprints. The optional version 3 extension was absent in both releases |
| Topic interruptions | Both 20-move dialogues (controlled and natural) matched through interruption, return and reassessment. Guidance handling also matched in versions 9, 10 and 11 |
| Pilot | All eight trial records matched in full. The two archives each verified 150 states |
| Iris benchmark | 84 matched trial records |
| Iris task utility | 132 matched trial records |
| Iris explanation quality | 150 matched offline trial records |
| Recovery | Each Iris study regenerated one missing case from a copy of the preceding release's results. All 82 regenerated trials matched. Original provenance files remained unchanged |

For the Iris checks, compare the non-timing columns of each case's trial CSV or the non-timing fields of the stored quality trial body. These include trace digests. Execution times, gzip headers and hashes of records containing run-specific timings can differ. The quality comparison uses the five offline policies with informative and withheld feedback. No live OpenAI calls were made.

The pilot crosses two scenarios, two feedback scripts and two EUM dependency profiles. Six dialogues reached the goal. The two scripted aborts occurred under the minimal profile after negative then positive feedback, one per scenario. An abort is a dialogue outcome and is included in verification.

## Repeat the checks

The commands below run the suites and local smoke studies. The comparisons above also used saved traces and results from earlier releases. Use a fresh checkout, Python 3.12, Node.js and unused output directories. Run the following in a terminal at the project root.

```bash
python -m pip install -r requirements-dev.txt -c requirements-tested.txt
python run_tests.py --ui
python run_app.py demo --trace results/demo_trace.json
python run_app.py replay results/demo_trace.json
python run_experiments.py pilot --output results/experiments/pilot
python run_experiments.py --verify results/experiments/pilot
python run_experiments.py iris --mode smoke --skip-analysis --output results/checks/iris
python run_experiments.py iris-tasks --mode smoke --skip-analysis --output results/checks/tasks
python run_experiments.py quality --mode smoke --no-llm --skip-analysis --output results/checks/quality
```

The UI tests use a simulated DOM and local HTTP fixtures. The language-model tests use mocks. A live API, the optional external backends, graphical browser interaction, Windows/Spyder and hosted GitHub Actions were outside the local test environment. See the [development guide](../CONTRIBUTING.md) to run individual suites.
