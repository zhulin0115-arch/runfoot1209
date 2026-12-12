# Read-only straight-line diagnostic evaluation

Exactly one authorized Flux GPU task, one GPU, at most1200seconds, no PPO
updates, no automatic retries and no hardware changes. Compare byte-pinned
model11000 vs model11432 at body-frame forward commands1.0 and2.5m/s, with
vy=0 andwz=0 and heading-hold disabled. Each of four tests uses4096 environments,
seed4242,8second ramp plus20second measurement.45second episode horizon is
verified at runtime; non-timeout terminations and timeouts remain separate.

All positions are relative to EACH initial position and heading, never global
world-y; left is positive lateral displacement in this initial frame. Heading
is obtained from scalar-first root_quat_w and unwrapped frame-to-frame across
the +/-pi branch. Signed lateral/body-y velocities and signed body-z angular
velocities are separate from net world-heading changes, not integrated as if
body-z rate were identical to world-heading derivative. The reset-sampled
command can appear in the first policy observation (one control step).

Final summary metrics cover surviving initial trajectories only and include
mean,p05,p50,p95,max-absolute signed lateral displacement, heading change,
maximum excursion,bodyvx/bodyvy/bodywz and speed tracking. Left/right/neutral
counts use diagnostic deadbands5cm and2degrees, NOT hardware acceptance limits.
One seed and one short horizon do not establish repeatability or hardware safety.

Every trajectory has an explicit survival mask and last valid state. Terminated
trajectories are excluded BEFORE observing autoreset positions; their last valid
states are retained for diagnostics but never treated as completed endpoints.
All4096 environments' initial-frame paths are saved at1Hz plus final endpoints,
with final per-environment signed metrics in compressed JSON. Generated file
size/SHA256 receipts are emitted, but platform downloadability requires a later
independent download and verification. Metrics are emitted in small groups so
the existing bounded log mirror does not drop a large scalar summary event.

Original uploaded input archives are reused and verified, as in the successful
task114. The native11432 mount is cross-checked. Policy weights and input archives
are checked again afterwards. Original training, robot entry and deployment
files remain unchanged. CPU tests cover initial-frame invariance, signed left/
right drift, mixed-side cancellation, heading unwrap, resets, empty cohorts,
truncation, finite values, log forwarding and preexisting input regressions.