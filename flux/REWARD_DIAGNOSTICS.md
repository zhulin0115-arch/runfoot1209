# Reward/phase diagnostics only — not a new training trial

Base: completed task TASK_20261213_157, commit
635cd497dd4e959a4e98f0a40c3e6793fe187a8e. Its candidate remains rejected;
the original model_11432.pt is still the retained baseline.

Only curriculum_worker.py wiring and a new reward_diagnostics.py are changed.
No reward/config/observation/action/curriculum/randomization/KL/LR/update-budget
or evaluation changes. No GPU job is started by these changes or CPU tests.

## Measurement contract

* Read original RewardManager.compute output before wrapper clips it to [0,100].
  Never call a reward function again. Preserve native return objects.
* Copy termination masks and named causes before environment auto-reset.
  Count timeouts separately; record simultaneous termination+timeout and
  overlapping causes explicitly. Endings with no named cause are unclassified.
* Reconcile cached term sums with the raw total, both directly and after dt.
  If neither agrees (rtol 2e-4, atol 2e-6, all environments), exclude that
  step's term contributions and count unavailable samples. Phase-specific
  valid denominators accompany contribution sums. No invented term breakdown.
* Phase labels describe commands at action time. Phase entries, env-steps,
  first-trajectory survivor exposure, ended episode duration sums and named
  causes are diagnostics, not task-success or hardware-safety metrics.
  Initial survivor exposure includes the step on which the first ending occurs.
* An ordered issued-request counter requires >=2.4m/s straight hold, braking,
  stand, left, right, release in one episode. It is NOT physical success.
  Current fixed cohorts do not issue that full chain; zero is expected, not
  proof that an unseen full-chain task was attempted and failed.
* Separate smoke/formal accumulators. Events retain the stage name. Evaluation
  is excluded. Flush every 10 updates, smoke completion, formal completion.
* Preserve stage-tagged events and formal aggregates in curriculum_result.pt.
  Diagnostic callback/sink failures disable diagnostics, not the original step.
  Original environment/manager exceptions propagate unchanged, with no retry.

## Validation boundary

CPU tests execute extracted native LimxDrlEnvWrapper methods and actual vendor
PPO, with fake Isaac manager APIs. Two consecutive updates compare diagnostics
on/off bitwise: actions, observations, rewards, dones, model/Adam states, losses,
RNG state and native call counts. Existing guard/snapshot/evaluator tests are
also rerun. These tests do NOT execute IsaacLab physics or the 510-input full
checkpoint on GPU. They do NOT establish CUDA determinism or timing neutrality.
Per-step GPU reductions stay on-device until flush; extra copies/kernels and
flushing still add overhead and could reduce updates under the unchanged
wall-clock budget. Any GPU compatibility/timing test needs separate approval.

No remote branch, W&B run, artifact or GPU task is created by the CPU test suite.

## Reproduce the new CPU tests from this branch

With the project's CPU Python dependencies (torch, numpy and the vendored
rsl_rl dependencies) installed, run from the repository root:

```sh
python flux/offline/test_reward_diagnostics.py
```

The 20-test suite uses the repository's native wrapper source and vendor PPO.
It does not import IsaacLab or launch the simulator. Evidence is under
flux/offline/reward_diagnostics_evidence/: the 20 new tests plus the 14 existing
guard/snapshot and 118 evaluator regression results (152 total). The separate
portable-checkout log repeats the same 20 new tests; it is not 20 extra tests.
Historical regression source is not repackaged as a portable suite here.