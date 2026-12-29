# System architecture

The project separates formal state transitions from application evidence, language interpretation and experimental evaluation. Its operational authority is the dialogue engine; a natural-language model cannot directly alter argument strengths, select an illegal move, or inject operation results.

```mermaid
flowchart TD
  UA[User / workspace] --> W[Web session API]
  W --> G[Controlled options or language grounding]
  G --> E[Formal dialogue engine]
  E --> P[Protocol, criterion and eligible-move strategy]
  E --> O[Observation extraction]
  O --> U[EUM induction and DF-QuAD]
  U --> P
  P --> E
  E --> X[Registered operation execution]
  X --> K[Scoped logical evidence]
  K --> P
  K --> L[Grounded presentation and review]
  L --> P
  E --> T[Trace and replay]
  T --> W
  W --> UA
```

## Main components

Paths in this table are relative to [adaptive_explanations/](../../adaptive_explanations/__init__.py). The research commands live in a separate top-level package.

| Area | Where to start | Responsibility |
| --- | --- | --- |
| Formal state | [core/engine.py](../../adaptive_explanations/core/engine.py), [core/dialogue.py](../../adaptive_explanations/core/dialogue.py) | Validate moves, apply transitions, enforce the budget and audit states. |
| User model | [core/eum.py](../../adaptive_explanations/core/eum.py), [core/criteria.py](../../adaptive_explanations/core/criteria.py) | Construct and evaluate the EUM, including PEN and NEP, and evaluate criteria. |
| Strategy | [strategies/topic_strategy.py](../../adaptive_explanations/strategies/topic_strategy.py), [strategies/assessment_focus.py](../../adaptive_explanations/strategies/assessment_focus.py) | Prioritise requests, revisit unresolved open topics and decide which assessment to offer. The controlled and natural adapters are in the same package. |
| Language | [language/grounding.py](../../adaptive_explanations/language/grounding.py), [language/conversation.py](../../adaptive_explanations/language/conversation.py) | Interpret utterances, route questions, extract feedback, select evidence, generate and review candidates. |
| XAI | [xai/operations.py](../../adaptive_explanations/xai/operations.py), [xai/methods.py](../../adaptive_explanations/xai/methods.py) | Register and run methods. Bind outputs to scoped evidence. The prediction adapter, Shapley calculations and model metadata live here. |
| Scenarios | [scenarios/registry.py](../../adaptive_explanations/scenarios/registry.py), [scenarios/factory.py](../../adaptive_explanations/scenarios/factory.py) | Select versioned specifications, construct engines, configure criteria and apply the controlled rubric. |
| Web | [web/api.py](../../adaptive_explanations/web/api.py), [web/static/workspace.html](../../adaptive_explanations/web/static/workspace.html) | Manage sessions and serve the chat, formal trace, EUM graph and standalone inspector. |
| Replay | [replay/verification.py](../../adaptive_explanations/replay/verification.py), [replay/natural.py](../../adaptive_explanations/replay/natural.py) | Reconstruct the applicable policy and verify moves, observations, strengths, evidence and outcomes. Controlled interactive profiles use [replay/metadata.py](../../adaptive_explanations/replay/metadata.py). |

## Python imports

Use the defining module for new code.

```python
from adaptive_explanations.scenarios.factory import make_scenario
from adaptive_explanations.core.engine import audit_trace
from adaptive_explanations.web.api import create_app

engine, data, oracle = make_scenario()
```

The [module map](../../adaptive_explanations/compatibility/modules.py) translates old names such as `adaptive_explanations.eum` to `adaptive_explanations.core.eum`. A lazy importer handles only listed historical names after normal resolution. Both paths share the same implementation, class identities and module state. The public packages `web`, `replay`, `language` and `xai` also export the symbols of the former single-file modules. The keyed Iris pilot retains its original imports to preserve its recorded launcher hash.

Keep new study code in [experiments](../../experiments/__init__.py). Use [the command registry](../../run_experiments.py) to locate the entry point of a study. The runtime packages do not import research modules during an ordinary web session. The historical CLI experiment command loads its implementation on demand.

## One turn

1. A user selects an option or supplies text. In natural mode the language layer considers the dialogue and available topics, maps the utterance to a legal formal move, or asks for clarification without committing a fabricated move. A review-first option is available.
2. The engine advances the accepted user move, extracts and validates observations, activates the corresponding arguments in the existing EUM, and evaluates their strengths.
3. The interactive scheduler prioritises a pending OPEN or ASK request. A COMPUTE is eligible only within the declared operation scope while a request is pending. Natural conversation materialises the selected operation on demand; controlled scenarios may prepare their fixed result registry at setup, but results enter K only at COMPUTE.
4. Evidence-grounded PRESENT moves are generated or selected, then evaluated by the formal engine. In natural mode a candidate must pass the recorded evidence/relevance checks and formal eligibility; the LLM is not a proof of semantic correctness.
5. The strategy continues based on estimated understanding and need. It may issue CHECK or CLARIFY, solicit a demonstration, close an eligible completed topic, or resume a remaining open topic. An explicit new OPEN/ASK takes precedence. The dialogue budget is not a success criterion.
6. The session returns conversational messages and the exact formal prefix, EUM state, strengths and evidence. Exported records can be replayed offline.

## Natural conversation and replay

[The policy catalogue](../../adaptive_explanations/language/policies.py) associates each supported natural policy with its replay manifest, implementation and source files. A live session selects by version. The offline verifier selects by recorded name, checks the matching manifest version and reconstructs the session with the same factory. An unknown profile is rejected. The optional historical version 3 requires its original expanded-domain modules, which were absent from the source distribution.

The workspace requests natural policy 14 and controlled policy 6. The API still defaults to natural policy 12 and controlled policy 4 for clients that omit the version. The current natural implementation is [NaturalConversationV14](../../adaptive_explanations/strategies/natural_assessment.py). It combines three components.

| Component | Responsibility |
| --- | --- |
| [TopicScheduling](../../adaptive_explanations/strategies/natural_adaptive.py) | Preserve the user's request when continuing a topic, collect scheduled candidates and count presentations. Each concrete adaptive policy defines its own assessment scheduling. |
| [IntentRouting](../../adaptive_explanations/language/intent.py) | Resolve explicit requests and distinguish them from check answers. [CheckFeedback](../../adaptive_explanations/language/feedback.py) handles unambiguous local replies and records their observations. |
| [GuidedConversation](../../adaptive_explanations/language/guidance.py) | Route clarification and guidance, combine history with the current legal choices, select acquired facts and review the generated answer. |

The historical classes and named factories remain importable. Version numbers describe behaviour and trace formats. Use `engine.chat_policy` to identify a profile. A newer class no longer subclasses every previous version. The catalogue test checks this boundary and exercises live export and offline replay for every bundled profile.

## Browser views

The HTML files retain their page-specific controls. [session_setup.js](../../adaptive_explanations/web/static/session_setup.js) builds the session configuration. [chat_view.js](../../adaptive_explanations/web/static/chat_view.js) handles request transport, chat labels, status and message rendering for the chat and workspace. The workspace owns its pending messages and dropdown.

[trace_view.js](../../adaptive_explanations/web/static/trace_view.js) draws the timeline, EUM and move details for the workspace and inspector. The host supplies the trace, topic labels and move selection callback. Each view retains its original layout scale, evidence detail and navigation controls. The inspector polls for live sessions. The workspace synchronises with its own chat or reads a saved trace. The renderer reads the selected formal prefix without changing the trace.

For a new scenario, see [Scenario architecture](SCENARIO_ARCHITECTURE.md). For exact strategy behaviour, see [Focused assessment](FOCUSED_ASSESSMENT_STRATEGY.md) and [Replay verification](REPLAY_VERIFICATION.md). For research scope and reproducibility, see [Research guide](../RESEARCH.md).
