"""Pinned compatibility transitions for the synthetic scenario through Step 2C.

These are normalized-text SHA-256 source fingerprints, not digital signatures.
Both ends must match before the replay verifier may attempt an old manifest.
Replay still rechecks all states/decisions with the refactored implementation.
Do not automatically regenerate this allowlist on application startup.
"""
from adaptive_explanations.compatibility.sources import pinned, study_transition

STEP1_SOURCE_SHA256 = {'eum.py': 'ca3322b7d8ce81acee7f4b09f2d69e0aca5d38959fc0fb3a0c943390a75b3670',
 'dialogue.py': '0b741f92bd180c5c5d33b8ea7b21bd78bbb85cd94e19da154d57245630274d03',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': 'cdc1891bc93be29806da004b7d4504ef1f95f6bcadcf2db280ea9ce2ccfde504',
 'scenario.py': '95ff19a99c662f6d5ef38ccca0c03754a7fb52768774603380c021276705aff6',
 'xai.py': '03cfac93ee7562628db43a14335c7493df925f077943ce67392ea45692ffd0a4',
 'language.py': 'b8cb07489491a6986770d1af519b5da1400f8d1da6b0a7dfe0186be618ec50b6'}

STEP2A_SOURCE_SHA256 = {'eum.py': 'ca3322b7d8ce81acee7f4b09f2d69e0aca5d38959fc0fb3a0c943390a75b3670',
 'dialogue.py': '0b741f92bd180c5c5d33b8ea7b21bd78bbb85cd94e19da154d57245630274d03',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': 'cdc1891bc93be29806da004b7d4504ef1f95f6bcadcf2db280ea9ce2ccfde504',
 'scenario.py': '192faecfc1ba2f4068c8983ec4bcec9947a280f186f9990b14dd3f4709ada23f',
 'xai.py': 'eb9d21fee1323a083c4cce536738132d70c59b676bb86360eea192ece94f787a',
 'language.py': 'b8cb07489491a6986770d1af519b5da1400f8d1da6b0a7dfe0186be618ec50b6',
 'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
 'scenario_spec.py': '8001aa467be4c6c21dc5bb7190b2ae4c1fcb3ef433f0f24186079d16746e2c09',
 'scenario_registry.py': '7192109a7164da446f9165e2a1ec8bb826e11370ccf23bb16998313924f3fb37',
 'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
 'scenarios/synthetic_machine.py': '7d63256529c916cc57ce27dbeecbf5c0081316c440c95e8a4184d73cb36bb055'}

STEP2B_SOURCE_SHA256 = {'eum.py': 'ca3322b7d8ce81acee7f4b09f2d69e0aca5d38959fc0fb3a0c943390a75b3670',
 'dialogue.py': '0b741f92bd180c5c5d33b8ea7b21bd78bbb85cd94e19da154d57245630274d03',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': 'cdc1891bc93be29806da004b7d4504ef1f95f6bcadcf2db280ea9ce2ccfde504',
 'scenario.py': '192faecfc1ba2f4068c8983ec4bcec9947a280f186f9990b14dd3f4709ada23f',
 'xai.py': 'eb9d21fee1323a083c4cce536738132d70c59b676bb86360eea192ece94f787a',
 'language.py': 'b8cb07489491a6986770d1af519b5da1400f8d1da6b0a7dfe0186be618ec50b6',
 'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
 'scenario_spec.py': '85f1ee9b42e9676a8acd48936112a52a268ff0d066aca8ca1fef7b2521d9710c',
 'scenario_registry.py': '7192109a7164da446f9165e2a1ec8bb826e11370ccf23bb16998313924f3fb37',
 'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
 'scenarios/synthetic_machine.py': 'c4e95bbfb5ed3a80499bfc1a553554072988776f8355b1345c49d0316bc1f221',
 'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
 'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae',
 'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc'}

STEP2C_SOURCE_SHA256 = {'eum.py': 'ca3322b7d8ce81acee7f4b09f2d69e0aca5d38959fc0fb3a0c943390a75b3670',
 'dialogue.py': '0b741f92bd180c5c5d33b8ea7b21bd78bbb85cd94e19da154d57245630274d03',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': 'cdc1891bc93be29806da004b7d4504ef1f95f6bcadcf2db280ea9ce2ccfde504',
 'scenario.py': '192faecfc1ba2f4068c8983ec4bcec9947a280f186f9990b14dd3f4709ada23f',
 'xai.py': 'eb9d21fee1323a083c4cce536738132d70c59b676bb86360eea192ece94f787a',
 'language.py': 'b8cb07489491a6986770d1af519b5da1400f8d1da6b0a7dfe0186be618ec50b6',
 'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
 'scenario_spec.py': '85f1ee9b42e9676a8acd48936112a52a268ff0d066aca8ca1fef7b2521d9710c',
 'scenario_registry.py': '5db82f275da93ca2aaae291c16f3ea689d00a2fc0c9e4a6429d1d0388ed743a9',
 'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
 'scenarios/synthetic_machine.py': 'c4e95bbfb5ed3a80499bfc1a553554072988776f8355b1345c49d0316bc1f221',
 'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
 'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae',
 'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
 'scenarios/iris_classification.py': '3fb3fad3b9d4aff4010c40747fa8035f307aea8bffb38eb8098a43ab89ca44a3'}

# Pinned terminology-only source transition.
POS_NEG_SOURCE_SHA256 = {'eum.py': 'ade52db20a8c9464f887de21d45bf2fbc5f8c3059c6c7b84ddc59774e8393e1a',
 'dialogue.py': '40ef35740249b86e911012e2edae623615eef334fe1f6c9e19c16c7e14106482',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': '67d2492256eb80d81623172cdea6ef96f245184a897310ac23ef4bfc3bbea279',
 'scenario.py': '3fb745a7c3dcac4471db87a1902d27e0e716517520e5986bbfd15036659dd346',
 'xai.py': 'a951855879bb7a9cf12944c272dcb16ed5db74c6f4bd565b80cd67a04f724344',
 'language.py': 'a54fb85b7fe7277af7584bf8f1a7bafdb0c49c87c762d1aec1ff1d03af4dc789',
 'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
 'scenario_spec.py': 'e8027e13e5a7ecefa50efd34fd82068425ad3ac61fd14d002a3a07bd44db385b',
 'scenario_registry.py': '5db82f275da93ca2aaae291c16f3ea689d00a2fc0c9e4a6429d1d0388ed743a9',
 'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
 'scenarios/synthetic_machine.py': 'a1009ae782f8d1508360922a63620587301347f50b4be9ea580d6dc8238fe766',
 'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
 'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae',
 'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
 'scenarios/iris_classification.py': '89262e054f5a0cb786e4138c4bca511526754f44fe68cb6e307a43d448f6c22e'}

# Pinned Iris v2 confirmation registry transition.
IRIS_CONFIRMATION_SOURCE_SHA256 = {'eum.py': 'ade52db20a8c9464f887de21d45bf2fbc5f8c3059c6c7b84ddc59774e8393e1a',
 'dialogue.py': '40ef35740249b86e911012e2edae623615eef334fe1f6c9e19c16c7e14106482',
 'engine.py': 'b4f4e4a997a00b0b9d3d4a3ecd1ea20ccbf1f77d1827c2273dfb7caeca96168c',
 'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
 'criteria.py': '67d2492256eb80d81623172cdea6ef96f245184a897310ac23ef4bfc3bbea279',
 'scenario.py': '3fb745a7c3dcac4471db87a1902d27e0e716517520e5986bbfd15036659dd346',
 'xai.py': 'a951855879bb7a9cf12944c272dcb16ed5db74c6f4bd565b80cd67a04f724344',
 'language.py': 'a54fb85b7fe7277af7584bf8f1a7bafdb0c49c87c762d1aec1ff1d03af4dc789',
 'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
 'scenario_spec.py': 'e8027e13e5a7ecefa50efd34fd82068425ad3ac61fd14d002a3a07bd44db385b',
 'scenario_registry.py': '33d032dd3579e0beb7974f45e941d264973b874722efe40f044bb1640ed69d06',
 'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
 'scenarios/synthetic_machine.py': 'a1009ae782f8d1508360922a63620587301347f50b4be9ea580d6dc8238fe766',
 'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
 'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae',
 'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
 'scenarios/iris_classification.py': '89262e054f5a0cb786e4138c4bca511526754f44fe68cb6e307a43d448f6c22e',
 'scenarios/iris_confirmation.py': '1e0580a171c46ccab45102f9be9d3747379548783843577913983a40266bcfc3'}


# Reviewed additive registration: no previous scenario or formal engine changed.
PRE_GRANULAR_SOURCES = {'experiment_source_sha256': {'experiment_design.py': '9fa96bbca0a66e1fd0ec04007a4747e5bd4482d380ecabc1bba08f67855fd002',
                              'experiment_metrics.py': '97b2e97652afd0953c1073c8d84e86ad4f0b3bf8cac89b2ea064e6eeb5ed6933',
                              'experiment_replay_compat.py': 'dac21ed8672ea73e45e2b0890d6926b48283c8b5dc965db0fecc808ed8b56448',
                              'experiment_runner.py': 'ba7c315aede30a5df6de60a373f8061b157f005e190e069f653f2a3556d9a7a7',
                              'replay.py': '665cf53176b320d06acf44b1143d2cd88a08a61d9f4a5cc6a228619054dbf841',
                              'trace.py': 'd92d5343b6cac64ac1a5565c3df3e720c791d1b05d18fe8bc1a760133223f284'},
 'formal_source_sha256': {'criteria.py': '67d2492256eb80d81623172cdea6ef96f245184a897310ac23ef4bfc3bbea279',
                          'dialogue.py': '67cb360229199b740f68acee77e23c9d20a5dc5bb607ff94a74f3cd1f85dd009',
                          'engine.py': '5e863ab23438cfcc37dc5c0617ab8d34b9131af6d288f55961f797387a3a876e',
                          'eum.py': 'ade52db20a8c9464f887de21d45bf2fbc5f8c3059c6c7b84ddc59774e8393e1a',
                          'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
                          'language.py': 'a54fb85b7fe7277af7584bf8f1a7bafdb0c49c87c762d1aec1ff1d03af4dc789',
                          'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
                          'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
                          'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
                          'scenario.py': '211951bea8c2c866900b7f7251ce27072e5e3696dfd3b33e63f1f5560fab4981',
                          'scenario_registry.py': '33d032dd3579e0beb7974f45e941d264973b874722efe40f044bb1640ed69d06',
                          'scenario_spec.py': 'e8027e13e5a7ecefa50efd34fd82068425ad3ac61fd14d002a3a07bd44db385b',
                          'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
                          'scenarios/iris_classification.py': '89262e054f5a0cb786e4138c4bca511526754f44fe68cb6e307a43d448f6c22e',
                          'scenarios/iris_confirmation.py': '1e0580a171c46ccab45102f9be9d3747379548783843577913983a40266bcfc3',
                          'scenarios/synthetic_machine.py': 'a1009ae782f8d1508360922a63620587301347f50b4be9ea580d6dc8238fe766',
                          'xai.py': 'a951855879bb7a9cf12944c272dcb16ed5db74c6f4bd565b80cd67a04f724344',
                          'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae'}}
POST_GRANULAR_SOURCES = {'experiment_source_sha256': {'experiment_design.py': '9fa96bbca0a66e1fd0ec04007a4747e5bd4482d380ecabc1bba08f67855fd002',
                              'experiment_metrics.py': '97b2e97652afd0953c1073c8d84e86ad4f0b3bf8cac89b2ea064e6eeb5ed6933',
                              'experiment_replay_compat.py': '588f3e45fece0fce153c68a2ad801c6f3be98214ddf511668cc7891ae22cf6e5',
                              'experiment_runner.py': '0c5050f83c8c08884a3329e1789460b3d629b4e25deb32aacf5f149b0b74e9d1',
                              'replay.py': '9292655a53457c31bfbb6d482ad3f99ffa389e74b3da5e45317bc3ef2fa2e2b0',
                              'trace.py': 'd92d5343b6cac64ac1a5565c3df3e720c791d1b05d18fe8bc1a760133223f284'},
 'formal_source_sha256': {'criteria.py': '67d2492256eb80d81623172cdea6ef96f245184a897310ac23ef4bfc3bbea279',
                          'dialogue.py': '67cb360229199b740f68acee77e23c9d20a5dc5bb607ff94a74f3cd1f85dd009',
                          'engine.py': '5e863ab23438cfcc37dc5c0617ab8d34b9131af6d288f55961f797387a3a876e',
                          'eum.py': 'ade52db20a8c9464f887de21d45bf2fbc5f8c3059c6c7b84ddc59774e8393e1a',
                          'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
                          'language.py': 'a54fb85b7fe7277af7584bf8f1a7bafdb0c49c87c762d1aec1ff1d03af4dc789',
                          'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
                          'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
                          'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
                          'scenario.py': '211951bea8c2c866900b7f7251ce27072e5e3696dfd3b33e63f1f5560fab4981',
                          'scenario_registry.py': '9388281694c11cb7fc560ae76751c3fa468b11fdd97384f079022a2a530d3ada',
                          'scenario_spec.py': 'e8027e13e5a7ecefa50efd34fd82068425ad3ac61fd14d002a3a07bd44db385b',
                          'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
                          'scenarios/iris_classification.py': '89262e054f5a0cb786e4138c4bca511526754f44fe68cb6e307a43d448f6c22e',
                          'scenarios/iris_confirmation.py': '1e0580a171c46ccab45102f9be9d3747379548783843577913983a40266bcfc3',
                          'scenarios/iris_granular.py': '27c972709d04324584fcfebecb599c4a033f307423a5fbad45d31dbf663bc263',
                          'scenarios/synthetic_machine.py': 'a1009ae782f8d1508360922a63620587301347f50b4be9ea580d6dc8238fe766',
                          'xai.py': 'a951855879bb7a9cf12944c272dcb16ed5db74c6f4bd565b80cd67a04f724344',
                          'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae'}}


def granular_formal_compatibility(recorded, current):
    return (recorded == PRE_GRANULAR_SOURCES["formal_source_sha256"]
            and current == POST_GRANULAR_SOURCES["formal_source_sha256"])


def granular_experiment_compatibility(recorded, current):
    # Runtime equality is still mandatory for actual experiment replay.
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    runtime = current.get("runtime_versions")
    if current != {**POST_GRANULAR_SOURCES, "runtime_versions": runtime}:
        return False
    if recorded == {**PRE_GRANULAR_SOURCES, "runtime_versions": runtime}:
        return True
    # Compose the already pinned launcher-path migration with this exact
    # additive registration. No hybrid new-formal/old-runner sources accepted.
    from adaptive_explanations.replay.experiment_replay_compat import PREVIOUS_RUNNER
    old_experiment = dict(PRE_GRANULAR_SOURCES["experiment_source_sha256"])
    old_experiment["experiment_runner.py"] = PREVIOUS_RUNNER
    del old_experiment["experiment_replay_compat.py"]
    return recorded == {**PRE_GRANULAR_SOURCES,
                        "experiment_source_sha256": old_experiment,
                        "runtime_versions": runtime}


# Reviewed evidence-acquisition scenario registration and opt-in extraction policy.
POST_EVIDENCE_SOURCES = {'experiment_source_sha256': {'experiment_design.py': '9fa96bbca0a66e1fd0ec04007a4747e5bd4482d380ecabc1bba08f67855fd002',
                              'experiment_metrics.py': '97b2e97652afd0953c1073c8d84e86ad4f0b3bf8cac89b2ea064e6eeb5ed6933',
                              'experiment_replay_compat.py': '6128c156a7a66e9cd3bb4ce153349900f08f5c1d2d289e0f899b4a0b580e9608',
                              'experiment_runner.py': 'ec47497ba5d4434d667952e1855d0bf09add761f81c22b1e47d9ed39bf593709',
                              'replay.py': 'c6c2bfd957d1b521a4d36b942b2a587f2b03b64ddf046168ceb3b67b6dd39c04',
                              'trace.py': 'd92d5343b6cac64ac1a5565c3df3e720c791d1b05d18fe8bc1a760133223f284'},
 'formal_source_sha256': {'criteria.py': '67d2492256eb80d81623172cdea6ef96f245184a897310ac23ef4bfc3bbea279',
                          'dialogue.py': '67cb360229199b740f68acee77e23c9d20a5dc5bb607ff94a74f3cd1f85dd009',
                          'engine.py': '5e863ab23438cfcc37dc5c0617ab8d34b9131af6d288f55961f797387a3a876e',
                          'eum.py': 'ade52db20a8c9464f887de21d45bf2fbc5f8c3059c6c7b84ddc59774e8393e1a',
                          'evidence.py': 'c7f1548a6e0d67d5408c448fc04029f91aefa883905607ec5579c1741f2c49fc',
                          'language.py': 'a54fb85b7fe7277af7584bf8f1a7bafdb0c49c87c762d1aec1ff1d03af4dc789',
                          'logic.py': '2b155220ca459e818593d27b10d79ad24fbc54009d807e82ec9e5cf4a6dadfa5',
                          'operations.py': '525605e95eeb8d8ac134122240f5b29774efb84155a88242c1f19d1acd96d135',
                          'prediction.py': '1553b4ee1613e4952f625933366135b73df66b4d15a25b38349b2a17ca1034d4',
                          'scenario.py': 'c5733fd357199bd9d3cd5f99d1c3f06e33dd8df2b23d91a04fd598b96bf8e5e6',
                          'scenario_registry.py': 'f03aa8bd2c9350e49c933e815edcf0605b85b836d50885a06a2920e9d75ed65d',
                          'scenario_spec.py': '2dda3f6d65fc0ef2b194b3a6c2a3e8832d951c318855b89b93de15087e662751',
                          'scenarios/__init__.py': '10e33d68eed54bdc733d8c3fcf1ada2469e6489ed7d10b0ed929fbe246da3fc1',
                          'scenarios/iris_classification.py': '89262e054f5a0cb786e4138c4bca511526754f44fe68cb6e307a43d448f6c22e',
                          'scenarios/iris_confirmation.py': '1e0580a171c46ccab45102f9be9d3747379548783843577913983a40266bcfc3',
                          'scenarios/iris_enriched.py': 'a278a65f3afff021ae2cc637515c5a72676aa1df37793f1e61d89e40964e3a44',
                          'scenarios/iris_granular.py': '27c972709d04324584fcfebecb599c4a033f307423a5fbad45d31dbf663bc263',
                          'scenarios/synthetic_machine.py': 'a1009ae782f8d1508360922a63620587301347f50b4be9ea580d6dc8238fe766',
                          'xai.py': 'a951855879bb7a9cf12944c272dcb16ed5db74c6f4bd565b80cd67a04f724344',
                          'xai_operations.py': '5a9f9d7bb2513ac43f5a15316b3ebabd1aa601a9701e856963d1d17a0d9406ae'}}

def evidence_formal_compatibility(recorded, current):
    previous = POST_EVIDENCE_SOURCES["formal_source_sha256"]
    return ((current == previous or pinned("formal", previous, current))
            and (recorded == POST_GRANULAR_SOURCES["formal_source_sha256"]
                 or granular_formal_compatibility(recorded, POST_GRANULAR_SOURCES["formal_source_sha256"])))


def evidence_experiment_compatibility(recorded, current):
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    runtime = current.get("runtime_versions")
    prior = {**POST_EVIDENCE_SOURCES, "runtime_versions": runtime}
    if study_transition("experiment", prior, current):
        if recorded == prior:
            return True
        current = prior
    if current != prior:
        return False
    previous = {**POST_GRANULAR_SOURCES, "runtime_versions": runtime}
    return recorded == previous or granular_experiment_compatibility(recorded,previous)


def scenario_existed_at(recorded_formal, identity):
    # The allowlists are checked independently by the respective replay readers.
    if identity == ("iris_granular_enriched",1):
        previous = POST_EVIDENCE_SOURCES["formal_source_sha256"]
        return recorded_formal == previous or pinned("formal", previous, recorded_formal)
    if identity == ("iris_granular",1):
        return recorded_formal != PRE_GRANULAR_SOURCES["formal_source_sha256"]
    return True
