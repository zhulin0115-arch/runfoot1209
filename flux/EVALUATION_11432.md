# Paired simulation evaluation, model_11000 vs model_11432

This branch adds an evaluation-only worker. It does not change the robot
deployment entry, policy interface, saved policy weights, or PPO training code.
No physical robot or robot IP connection is used.

- Same Isaac scene, 4096 environments, seed 4242 per test and policy.
- Fixed speed commands: 2.5, 2.85, 3.25 m/s, 8-second ramp + 10-second measurement.
- Transition test: 36 seconds, original schedule, abrupt-stop and ramped-stop
  half-cohorts, then left turn, right turn, and final stand.
- Evaluation episode horizon is **45 seconds**, not the 20-second training
  horizon. The instantiated horizon is checked before any evaluation reset.
- The wrapper's explicit `time_outs` mask distinguishes truncation from other
  terminations. Any truncation invalidates the evaluation. A non-timeout
  termination is not automatically a fall classification.
- Initial trajectories leave the cohort permanently on termination/truncation;
  reset trajectories are never silently counted as survivors again.
- Missing timeout telemetry, incompatible shapes, or inconsistent masks abort.
- Empty phase metrics are null, never misleading zero errors.
- Survivor-sample metrics can still have survivor bias; control-rate foot-pair
  contacts can miss brief impacts. A 36-second screen is not hardware acceptance.

Input checks occur before simulator startup: exact sizes and SHA256 digests for
both checkpoints, with no fallback to model_10500 or another baseline. Candidate
model_11432 uses Flux's native project-relative checkpoint directory mount. The
model_11000 baseline uses the verified input cache from completed task207. If the
cache is absent or altered, the worker fails before simulator initialization.

The worker hard alarm is 1200 seconds. One GPU task only, no automatic retry,
no training updates. Output `evaluation_result.pt` holds primitive result data,
not another trained checkpoint; its size/hash are emitted for independent
download verification. `evaluation-result.json` holds the same measurements.
Both input file hashes and loaded model weights are checked again afterwards.

CPU contract tests cover horizon regression, explicit timeout accounting,
post-reset exclusion, empty phases, event restoration, read-only input handling,
unchanged deployment code, and the absence of learning/backward calls. These
tests do not establish GPU execution or policy performance.