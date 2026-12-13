## Bounded simulator-only rollout integrity verification

Starting point: task241 stopped at the twentieth formal update's post-update
KL check. Nineteen updates passed; no quality evaluations completed. The maximum
sample contributes about97.5%of the sampled KL sum. This does not establish cause.

CPU reproduction used exact published wrapper blob
64a86463741678ab8feaf36698e49c0d7b1da8fd at commit
d8c1d320bba6644f31c1f7965764f2f9cda2a029 and actual vendor PPO. reset_idx writes
zeros into obs_hist in place before process_env_step stores transition.observations,
which still aliases that tensor. Terminal observations can therefore disagree
with stored behavior-policy means even BEFORE optimizer updates. Snapshotting
both actor/critic observations immediately after alg.act and before env.step
fixes this CPU reproduction without changing observation values or reset behavior.

ONE GPU job, independent600s worker alarm, no automatic retries or hardware use:
1. Fresh ORIGINAL11432 policy+deepcopied optimizer, snapshot ON,2-update smoke.
2. Fresh ORIGINAL11432 policy+optimizer, original aliasing path(snapshot OFF),
   <=32updates. Check <=4096 spread rollout states before each optimizer call.
   If pre-update max KL>1e-4, save exact sample/policy/context and block the update.
   Catch this expected probe stop ONLY. Genuine post-update KL/nonfinite failures
   abort the whole task and do not silently proceed to another optimization phase.
3. Discard ALL probe and smoke state. Fresh ORIGINAL11432 policy+optimizer,
   snapshot ON, <=32updates. Same command curriculum, seed43,lr1e-5,fixed schedule,
   same architecture/rewards/action and observation values. Existing post-update
   sampled-mean KL>.02 guard stays byte-identical and active in every phase.
4. Verified provisional checkpoints every5fixedupdates and at final32. Completion
   requires32fixedupdates and turn/release command coverage. No quality evaluation.

Context records action-time episode step, curriculum cohort, command, quaternion,
body linear/angular velocity; stored dones describe the outcome AFTER that action.
Archive observations, stored behavior mu/std/logprob/actions, replay mu/std and
policy for CPU re-analysis. Console events remain below existing4500byte cap.
Pre-update consistency checks are sampled, not full-rollout correctness proofs.
The probe vs fixed phases are not exact paired simulator trajectories: seeding
does not prove restoration of every physics/domain-randomization state.

No model promotion based on this plumbing test. If successful, next is paired
straight/braking/turn/release evaluation versus11432, then independent-seed
confirmation. Existing11451 remains provisional;11432 is not invalidated as a
performance baseline, though continuation-training data integrity needs repair.
No change to main branch. Worker alarm is not a billing or queue-release guarantee.