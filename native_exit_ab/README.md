# Native exit A/B — CPU-prepared diagnostic, not a policy candidate

Prepared on 2026-12-14 for the user's explicit CPU-only choice. No native/GPU
execution, task submission, branch publication, training or promotion is authorized.

## Question and controls

Does the same simulation stack crash on normal process exit without loading the
robot/policy, or only after the frozen v11 evaluation path has been exercised?

* A_minimal_app: same IsaacLab AppLauncher, headless, cuda:0, requested and
  independently read-back Python/native fast_shutdown=False. No explicit robot,
  task, policy, runner or rollout loading. Close through original WorkerSession.
* B_v11_P: original v11 `frozen_worker.main()` and `smoke_P` case, 16 environments,
  50 steps, original checkpoint 11432. No slew case in this diagnostic. Same
  input verification, rollout, close and result-file checks. Additional markers
  are installed by a WorkerSession subclass; no original source file is edited.
* Same interpreter/container/device for both; sequential separate processes.
  Package, image and assets must be pinned again before any future GPU submission.

## Additive observations

`exit_probe.py` opens a dedicated unbuffered faulthandler file before native
imports, rearms before app.close(), and records session close entry/return,
session run return, worker main return and one Python atexit callback. The atexit
callback DOES NOT prove that later callbacks, finalizers or native destructors
finish. Only the parent's actual OS process return code can establish clean exit.

Faulthandler is best-effort Python stack evidence, not a native debugger/backtrace.
Native libraries can replace handlers. Empty logs do not identify the cause.
No forced successful exit, flag workaround, blanket gc.collect(), exception
normalization, plugin-unload changes or suppression of SIGSEGV is included.

## Bounds and interpretation

This diagnostic intentionally collects B after an A failure IF time remains.
That is a different independent control, never a retry, and A's failure is kept.
Both cases have to exit code0 and pass their strict receipts/phase/flag checks
for `all_native_exits_verified=True`. Any nonzero exit remains a failure, even
when completion, app-close-return, exit-ready and atexit records all exist.

`diagnostic_observations_collected` means both cases were attempted and recorded;
it is NOT a success flag, a claim that both workers started, or a policy metric.
The parent returns nonzero unless both native exits are verified.

One shared absolute deadline, at most300s from the eventual submission; no reset
per case. A is capped at90s and must leave65s globally for B/finalization. B leaves
15s for finalization. A case with <30s remaining is not started. Budget exhaustion
means missing comparison evidence, not a clean result. Owned child process groups
are cleaned on normal/error/timeout paths. Original frozen inputs are staged
outside the logs/model-recovery directory.

Outcome interpretation (hypotheses, not causal proof):

| A | B | Next focus |
|---|---|---|
| clean | crash | Evaluation-path imports, scene objects, plugins and ownership |
| crash | crash | Shared simulation/runtime shutdown and version compatibility |
| clean | clean | One diagnostic success only; repeat the original two-case smoke before quality evaluation |
| crash | clean | Nondeterminism or control asymmetry; no claimed fix |
| incomplete | any | Insufficient evidence; no inferred cause |

These controls are not an ablation of a single library: B introduces several
imports and objects. In particular A success/B failure cannot uniquely blame
the policy, robot or one destructor. No running-stability improvement is tested.

## CPU checks and hand-off

`python -m unittest -v test_ab_compare` uses CPU fake receipts, stubbed process
returncode-11 (never an induced SIGSEGV), and tiny local Python subprocesses.
Original v11's 219-test suite is rerun separately, with its package bytes checked.
These checks do not execute IsaacLab or validate native compatibility.

The ZIP includes this directory's source and a byte-identical `baseline-v11/`
package. No checkpoint/input archive/credential/signed URL is included.

The parent CLI requires an explicit --execute-native switch plus baseline root,
task identity, original input archive/checkpoint, output path and absolute
deadline. A switch is NOT spending authorization. There is no submission client.
Before a future real run: obtain fresh GPU approval, publish an independent
branch/package without changing main, attach the baseline runtime/assets, verify
image/GPU/price/source readbacks, and start an independent submission-deadline
watchdog BEFORE requesting GPU. The in-process timer alone is not protection
against startup hangs/native stalls. No GPU submission is made during preparation.