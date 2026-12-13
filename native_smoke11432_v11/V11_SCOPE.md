# v11 — CPU-only hook lifetime candidate

Prepared after TASK_20261213_458; no GPU task or training is authorized here.
Older scope/readme files are historical and do not grant execution authority.

## Evidence, not a crash diagnosis

In v10 both Python and native fast_shutdown were False. P-only self-checks
completed, SimulationApp.close returned, and exit-ready was written; the worker
then terminated with SIGSEGV (-11). P+slew did not start. Native cause remains
unknown. An exit-ready receipt is not proof of process returncode zero.

A deterministic CPython CPU probe of actual hook classes, with cyclic GC
temporarily disabled, finds v10 command/termination hooks retain themselves and
fake native owners after restore. All three method overrides leave an instance
attribute holding the original bound method, introducing an owner self-cycle
when the method was originally inherited. Explicit cyclic GC releases these
fake objects. This demonstrates delayed object release, not a permanent leak
or proof of the native crash mechanism.

## One candidate axis: exact owned hook restoration

- Snapshot whether a method override existed on the instance before patching.
- Restore that exact override, or remove only our temporary attribute to restore
  inherited descriptor lookup. Do not store an inherited bound method on itself.
- Clear cached self-bound methods after restoring command/termination hooks.
- Unwind installed hooks in reverse order, including partial-install failures;
  refuse to overwrite a later unowned override.
- No blanket gc.collect, explicit native-object destruction, forced os._exit,
  signal handling workaround, or normalization of nonzero process status.

worker_runtime, frozen_worker, isolated_smoke_workers, task_entry, shutdown
settings, checkpoint, control parameters, rollout dimensions/timing, training
guards, result checks, and parent returncode-zero requirement are unchanged.

CPU tests are not IsaacLab/native destructor validation. A future, separately
approved short GPU smoke must still require both 16-env/50-step cases, strict
False/False shutdown readbacks, immutable 11432, valid results, returned closes,
exit receipts AND actual process status zero, within a submission-relative cap.
No quality improvement, native root cause, or GPU success is claimed.