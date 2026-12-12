# Bounded curriculum continuation from model11432

One simulator job, one4090D,2700-second worker alarm, no automatic retry,
no hardware deployment or main-branch mutation. This application limit is not
a billing cap or a guarantee of immediate resource release.

Mandatory2-update CUDA smoke checks finite parameters/gradients/loss, sampled
post-update KL, actual command hook use and weights-only roundtrip of both
policy/optimizer. Smoke is plumbing, not quality evidence. Discard smoke state;
freshly load the original SHA-pinned11432 policy AND optimizer before formal PPO.
At most200 formal updates,lr1e-5 fixed,4096envs,original510-input/31-action actor,
167-input critic, original20s training horizon and existing reward/safety terms.
Train soft time budget<=1000s, reserve>=1500s for paired evaluations/output.
Save every50 updates. Time/guard failure never authorizes another GPU job.

Only the command curriculum is the experimental intervention. Interleaved
env-ID slots assign60% straight,20% braking,20% low-speed turn/release:

* Straight:1/1.75/2.5mps evenly,6s ramp then hold until20s timeout.
* Braking:2.5mps reached at6s,hold until10s,half step-stop at10s,
  half4s ramp-stop until14s;remaining time standing.
* Turn:2s ramp to.2mps,left+.25rad/s at4–9s,right-.25 at9–14s,
  thenzero/stand. Manual turn takes priority;release latches current heading.

Commands are written inside native `_update_command`, before next observations,
not secretly injected after an action has already been chosen. Reset relatches
actual heading. Hold gain2/pi,requestcap.5rad/s;not actuator saturation/torque.
No lateral-position feedback and no new hidden goal reward.

Guard: on <=4096 deterministically spread rollout states, compute old-to-new
Gaussian KL,clip fraction,entropy independently of the fixed LR scheduler.
Sample meanKL>.02,nonfinite parameters/gradients/losses,invalidstd,changedLR
abort further updates. This POST-update sampled guard does not constrain all
states or roll back the minibatches already run. Such a run is not accepted.

After training, use45s evaluation horizon only. Both11432 and candidate use
seed4243 and identical unchanged evaluation functions:
1.0/2.5mps straight withgain2/pi (8s ramp+20s measurement);
36s stop/turn/release with BOTH1/pi and2/pi gains.
Thus4straight+4transition evaluations. Preserve no-timeout ending attribution,
phase/cohort failures, speed/path/heading/contact telemetry. Native candidate
and gzip trajectory bytes are in outputs; local save is NOT independent
platform download verification. All outputs provisional,not for hardware.

Later confirmation needs another seed and additional1x straight regression;
this single-seed candidate screen cannot establish robustness/noninferiority.