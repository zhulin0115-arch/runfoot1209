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
both checkpoints, with no fallback to model_10500 or another baseline. Upload
`paired-checkpoints-11000-11432.tar.gz` unchanged to Flux Personal Storage root.
The worker reads `/personal/paired-checkpoints-11000-11432.tar.gz` without any
network download, validates its exact 15,213,582-byte size and SHA256
`57b11d844ef3d4dfed85d54cfb2b47c45c930448526fcbf31d2d0a8921e013ed`,
rejects unexpected members/links/paths, and verifies both checkpoint payloads
before materializing either. It never uses another task's temporary cache.
The original `/personal/pilot-inputs.tar.gz` is still required for robot assets
and configuration. The native 11432 checkpoint mount remains cross-checked.
Missing/corrupt files abort before simulator initialization. The input archives
are rechecked after the evaluation. No existing input file is overwritten.

The worker hard alarm is 1200 seconds. One GPU task only, no automatic retry,
no training updates. Output `evaluation_result.pt` holds primitive result data,
not another trained checkpoint; its size/hash are emitted for independent
download verification. `evaluation-result.json` holds the same measurements.
Both input file hashes and loaded model weights are checked again afterwards.

CPU contract tests cover horizon regression, explicit timeout accounting,
post-reset exclusion, empty phases, event restoration, read-only input handling,
unchanged deployment code, and the absence of learning/backward calls. These
tests do not establish GPU execution or policy performance. The offline revision
passes 53 CPU tests, including exact archive extraction and checkpoint iteration
checks, malformed archive rejection, and no-network/pre-simulator checks.

The staged diagnostic revision hashes original archive/member files in 1 MiB
chunks and copies extracted files in bounded chunks. It emits start/completion
events for original size/hash, member validation, destination creation,
extraction, manifest/member hashes, native checkpoint verification, and paired
checkpoint materialization, plus a ten-second heartbeat with the current and
last completed input stages. CPU integration reaches the simulator-launch
boundary with the actual pinned archives; the simulator itself is mocked there.
An offline archive-check event keyword collision is also fixed. Neither this
fix nor the CPU checks establish the cause of the previous worker's abrupt exit.