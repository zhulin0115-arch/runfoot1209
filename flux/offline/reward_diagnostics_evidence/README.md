# Diagnostic-only CPU evidence

152 unique CPU tests passed: 20 new diagnostic tests, 14 guard/snapshot tests,
118 evaluator tests. portable-tests.log reruns the SAME 20 new tests against
repository-layout native vendor PPO and AST-extracted native wrapper methods.
It is not 20 additional distinct tests. Fake Isaac manager APIs are used.

Run the new suite from a checkout (torch and vendor dependencies installed):
`python flux/offline/test_reward_diagnostics.py`

verification.json and tests.log preserve the original local validation context;
its test_source_sha256 names the original sandbox-harness source. The published
test has repository-relative setup and a fixture-based source contract instead.
All 20 tests pass after this packaging adjustment. Original harness is included
as test_reward_diagnostics.original.py.txt for traceability, not as a second suite.
verification.json remote_changes_made=false records validation BEFORE GitHub
publication; it is not a statement about subsequent publication.

No GPU task, W&B run/artifact, model output, or main-branch update is created.
No IsaacLab physics/CUDA execution, full-checkpoint comparison, or timing claim.
Baseline source fixture hashes refer to completed157 commit
635cd497dd4e959a4e98f0a40c3e6793fe187a8e. Its candidate stays rejected;
original11432 remains retained. No automatic launch command is part of tests.
