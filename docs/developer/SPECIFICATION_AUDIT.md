# Formal conformance and limitations

The executable specification separates the formal framework, an instantiated scenario, the selected strategy and the language and application layers. These notes describe the checked implementation rather than asserting correspondence to an unpublished or unavailable version of a manuscript.

## Explanation user model

The EUM represents each topic with distinct knowledge, understanding and need arguments. Observations have a type, topic and time, and are mapped injectively to observation arguments. The images of the mappings are pairwise disjoint. The normative `pen_nep` dependency profile requires:

| Relation | Direction | Type |
| --- | --- | --- |
| KU | Knowledge to understanding | Support |
| UN | Understanding to need | Attack |
| RN | Request observation to need | Support |
| PU | Positive observation to understanding | Support |
| NU | Negative observation to understanding | Attack |
| DK | Demonstration observation to knowledge | Support |
| PEN | Later positive observation to an earlier negative observation on the same topic | Attack |
| NEP | Later negative observation to an earlier positive observation on the same topic | Attack |

The global model declares a finite observation universe. The engine activates observation arguments over the dialogue and induces the active subgraph without erasing earlier observations. The minimal construction uses exactly its required dependencies; the construction's acyclicity and attack/support disjointness are separately tested, not claimed for arbitrary EUM membership. The six-dependency `minimal`, PEN-only and NEP-only profiles are explicit ablations.

Exact reference DF-QuAD uses rational arithmetic. The optional QBAF-Py adapter uses the external library's numerical semantics; its equality tests and threshold limitations must be considered separately. The strengths are model estimates, not direct observations of human cognition.

## Protocol, eligibility and transitions

The formal engine validates the move's type, topic, operation and evidence against the declared vocabulary and valid protocol prefix. For a pending OPEN or ASK request, intervening COMPUTE moves must use operations associated with the requested topic before the explainer's same-topic PRESENT or CLARIFY. Formal questions require a subsequent user move; ANSWER is constrained to an appropriate preceding question. The user can otherwise make eligible requests or close topics. No runtime policy changes the set of EUM dependencies.

For a PRESENT, the engine requires nonempty, satisfiable acquired evidence and checks that the declared claims follow using the implemented logical fragment. A COMPUTE is what introduces result literals into K, even when a controlled scenario has prepared the result table in advance. Natural-mode extraction and presentation review record semantic classifications and supporting facts; the formal check is only as good as the supplied claim mapping and extraction.

After each valid move, the engine records the prefix and induced EUM. A well-formed completed dialogue is successful only when its goal and required verification predicates hold. Budget exhaustion, an undefined strategy and user abort are not successful completion. The interactive candidate providers instantiate the partial strategy using explicit finite or reviewed candidates, not an exhaustive search over unrestricted natural language.

## Verification obligations

| Obligation | Regression coverage |
| --- | --- |
| EUM mapping and dependency conformance, minimal construction and induced states | `tests/core/test_eum.py`, `test_eum_conformance.py`, `test_temporal_eum.py` |
| Exact semantics and optional external agreement | `tests/core/test_eum.py`, `test_temporal_eum.py` |
| Prefix rules, goal and eligibility, evidence/faithfulness, transition properties | `tests/core/test_protocol.py`, `test_engine.py`, `test_modelcheck.py` |
| Application scope, facts, counterfactual and attribution computation, trace integrity | Integration suite |
| Observation routing, feedback, incomplete understanding, interrupted requests and replay compatibility | Conversation suite |
| Reproducible experiment designs and methods | Research suite |

The bounded model checker exhaustively explores its explicitly declared small instance. This is not a universal proof. Those checks, simulated-recipient studies and formal audits cannot establish validity of self-reports, general explanation faithfulness beyond the declared facts, or comparative human effectiveness.

## Attainability

In the default synthetic example, base U is 0.2, base K is 0.4, and positive and negative observation weights are 0.6. Under the six-dependency minimal profile, one persistent negative attack of strength 0.6 bounds U by 0.52 even if total support reaches 1. PEN and NEP let later contradictory observations revise the strengths of earlier observations in the normative model. They do not guarantee threshold attainment under arbitrary feedback, evidence availability or parameters. See [Goal attainability](../studies/GOAL_ATTAINABILITY.md) and [Focused assessment](FOCUSED_ASSESSMENT_STRATEGY.md).
