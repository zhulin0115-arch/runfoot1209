## Diagnostics-only follow-up to TASK_20261213_157

No GPU task is submitted by this change. Reward functions/weights, clipping,
commands, observations/actions, optimizer settings, guards, evaluation protocol,
budgets and source checkpoint remain unchanged. The only worker edits install,
activate/deactivate, flush, and save the observational probe.

### Capture points and units

`RewardManager.compute` is called exactly once as before. Its returned raw reward
is cloned before the native wrapper clips it and before reset clears buffers.
`TerminationManager.compute` is also called exactly once; per-term masks and
termination/timeout masks are cloned before reset. Original return objects are
returned untouched by these manager hooks; wrapper return values are unchanged.
There is no additional reward-function evaluation, action draw or RNG use.

Cached `_step_reward` is private SDK state. Accept weighted-rate-times-dt or
weighted-per-step units ONLY after its per-env sum reconciles to the raw reward
with atol1e-6/rtol1e-4. Missing/mismatched/nonfinite term data is unavailable,
never a fabricated zero contribution. All-zero initial totals do not establish
units. Each phase reports valid/unavailable component sample denominators.

### Metrics

Every10completedupdates, after2smokeupdates, and at formal-training completion:
- Per-phase raw/clipped sums and means, negative-total and upper-clipping ratios.
- Reconciled weighted term sums (per-control-step units, not raw unweighted terms).
- Non-timeout terminations, truncations (including simultaneous termination),
  episode endings, unknown causes and overlapping per-term cause counts.
- Initial-trajectory survivor counts separate from replacement episodes.
- Ordered command-chain counts, requiring a fast-hold request>=2.4m/s,
  brake, stand, left, right, release in one nonterminated trajectory.

Phases use PRE-step episode age and command, not reset episode age: straight
ramp/hold; step-stop approach/hold/brake10-14/stand14-20; ramp-stop
approach/hold/brake/stand; turn approach/left/right/release; unknown explicit.
The step-stop brake/stand boundary14s is a diagnostic window only: the existing
step-stop command remains zero for the whole10-20s interval.

Rows are cumulative stage snapshots, NOT additive deltas. Smoke/formal counters
are separate. Initial survivors never revive on automatic reset. Cause counts
can overlap and must not be summed to estimate unique ended episodes. An ordered
command chain is NOT a claim of physical stand stability or task success, and
does NOT alter the existing training coverage gate.

### Persistence and failure behavior

Events are emitted to the existing event stream and retained in
`curriculum_result.pt.training_diagnostics`, including phase columns, term names,
cause names/timeout flags, validity counts and complete diagnostic event history.
This avoids relying solely on the external live observer, which lost most of157's
training curve. No W&B observer/controller or new remote job is installed here.

An observer exception emits `training_diagnostics_disabled` and disables
subsequent capture; it does NOT alter rewards or stop policy training. A disabled
probe is explicitly NOT a passed diagnostic result. Native simulator/reward
exceptions are not swallowed. Probe initialization still validates manager APIs.

### CPU verification and limits

Run `python offline/test_reward_diagnostics.py` from a full repository checkout.
Tests use AST-extracted original wrapper methods and actual vendor PPO on CPU.
The A/B integration performs two updates with10epochs*4minibatches each,
comparing policy, optimizer, losses and RNG state bit-for-bit with diagnostics
off/on. AST comparison removes only probe wiring and verifies the remainder of
the worker equals157. Hash assertions protect commands, guards and evaluators.

This is not Isaac/CUDA runtime certification or proof of identical GPU learning.
Private manager buffer compatibility and logging/synchronization overhead still
need a separately authorized bounded GPU smoke test. No historical missing
reward components or curves are reconstructed by this patch.
