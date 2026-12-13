## Snapshot-corrected bounded PPO and paired performance screen

Parent c8dafa27f5a96494cb617ae2d79a518272c092e1,task137. The original aliasing
path reproduced data inconsistency BEFORE twentieth optimizer update; saved
sample showed a terminal510-element observation zeroed by reset while stored
behavior mean still came from the nonzero action-time observation. Snapshot
fix passed32GPU updates: every sampled preupdate KL=0,largest postupdate mean
KL=.00633524545<.02. Trial137 failed its release-coverage gate, not PPO guard.

Actual captured timing:simdt.002*decimation5=.01controlseconds;32rolloutsteps
per update. Prior32updates=10.24simseconds,less than14s release or20s episode.
This task uses at most80formalupdates=25.6simseconds, checked on worker. A few
early resets do not establish phase coverage; require observed manual-turn AND
release/stand command samples and at leastone20s nominal collection horizon.

ONE4090D,2400s independent worker alarm,no automatic retries,no hardware changes.
Mandatory2update snapshot-enabled smoke; discard smoke weights AND optimizer.
Reload ORIGINAL SHA-pinned11432 policy AND deepcopied optimizer before<=80formal
updates,seed43,lr1e-5 fixed,4096envs,20s horizon. Snapshot actor+critic observations
immediately afteralg.act BEFOREenv.step. Published replay and KL guards unchanged:
sample<=4096 spreadstates; premaxKL>1e-4 or postmeanKL>.02 aborts. Not a full-state
trust-region guarantee. Capture exact diagnostic sample/policy/context on failure.

Architecture,action/observation values,rewards/safety and prior curriculum/gains
unchanged. No continued optimization of the old corrupted data path. No alias
probe in this task. Save verified provisional checkpoints every10updates and
final candidate BEFORE applying phase-coverage admission; checkpoint survival
does not imply successful trial. Formalsoftbudget<=400s,reserve>=1600s for evals.

Only after coverage/guard admission:45s EVALUATION-only episode horizon. Both
original11432 and candidate use the same seed4243,unchanged evaluation functions:
1.0/2.5mps straight,2xheading gain,8s ramp+20s measure (4cases total);
36s step/rampstop,stand,left,right,manualrelease at1xAND2xgain (4cases total).
Log survival/termination/truncation,command-phase/cohort attribution,heading,
lateral drift,speedMAE,foot/contact telemetry. Compare endpoints only alongside
survival metrics to avoid survivor-bias claims. Preserve rare stop failures.

This is a single-seed candidate screen,not safety/noninferiority certification.
New-seed confirmation and1xstraight regression remain later acceptance steps.
No promotion based on PPO reward or data-integrity pass alone. Baseline11432
performance measurements remain valid; the discovered storage bug affected
training data integrity,not a proof that the baseline evaluation was invalid.
No main branch changes. Worker alarm is not guaranteed billing/resource release.