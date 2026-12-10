# Native checkpoint collection candidate

This is an **unverified platform-integration candidate**, based on the exact
`0cb14aae12b07c394c092b0fe7f9d150b47ce2a4` training branch, not the older default
branch. It does not recover weights from an already-finished worker.

## Changes

- Keep original input archive reads and byte/hash verification unchanged.
- Stage generated outputs in `<repository>/logs/feet10500/<new-task-id>/` and
  extracted input files outside the source worktree. Existing output directories
  are rejected rather than reused.
- Preserve native TensorBoard scalar logging, native time/timestep accounting,
  JSONL metrics and bounded/redacted native training-summary forwarding.
- Explicitly save a final `train/model_<iteration>.pt`, including controlled soft
  stops that bypass the framework's normal final-save statement. The native save
  and `final_checkpoint.pt` serialize the same state, but their file hashes are
  not assumed identical: each serialization is checked independently.
- Add a separate CPU-only, synthetic checkpoint collection probe.

PPO, rewards, environment count, input verification, evaluation logic, resource
limits and seed are not changed. No model weights, raw task logs, signed URLs,
credentials, delivery plans or generated test checkpoints are included.

## Offline tests

With the repository checked out and PyTorch installed:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  python tests/native_collection/test_native_collection.py
```

Thirteen outer checks include an execution of six existing real-vendor CPU
lifecycle regressions. The fixtures use small synthetic environments and actual
PPO/runner/storage method bodies, not Isaac or real robot training. The native
writer is a test double: tests verify scalar calls, not real TensorBoard event
parsing. The packaged fixtures and pinned public IsaacLab source avoid dependence
on an earlier workstation, checkout, Git history or external downloads.

## Collection probe — separate approval required

`flux/collection_probe.py` imports only standard Python and PyTorch. It does not
read a robot model, train, call a network service or initialize W&B. It exclusively
creates a fresh `logs/collection_probe/PROBE_<label>/model_0.pt` containing about
8.18 MB of CPU zeros with explicit `probe_only` and `not_a_robot_policy` markers.
The checkpoint is **not a trained or deployable robot policy**.

A platform administrator/user can later configure a **new, separately labelled
probe task** to run this through `gm-run`, after confirming resource availability
and spend. Do not run it under an existing training task identity. This PR does
not create or start such a task.

The default 120-second observation window (maximum 180 seconds) is a bounded
test parameter, **not a verified SDK flush/wait contract**. All process-side
events retain `platform_download_verified=false`.

Acceptance requires an external observer to:

1. Confirm `model_0.pt` is registered on the new probe task, not a training task.
2. Download the registered file after the producer exits.
3. Compare downloaded size and SHA256 with `collection_probe_local_saved`.
4. Load using `torch.load(..., map_location='cpu', weights_only=True)` and check
   the synthetic markers and tensor shape `(2045000,)`.

Do not start full training until the platform acceptance succeeds. Public source
review did not establish `gm-run`'s exact discovery roots, filename handling or
shutdown upload-drain behavior. Directory alignment is a testable candidate,
not a guarantee; changing directories cannot recover old worker files.

## Independent verification helper

The read-only `flux/verify_collection_probe.py` verifies a downloaded synthetic
file against the producer's trusted local receipt: byte count, SHA256, explicit
synthetic/not-a-policy markers, and the float32 zero tensor's shape and contents.
It uses `weights_only=True` and loads the exact bytes that were hashed. It has no
network access or platform task creation logic. It does not establish download
origin, task registration, or that the producing process has exited; those facts
must be checked independently against the platform record. A receipt supplied by
the same untrusted source as a checkpoint is not independent authenticity proof.

For a later separately authorized platform probe, retain the producer's receipt
from its `collection_probe_local_saved` event or `local-receipt.json`. After the
producer has exited, independently download the registered file and run:

```bash
python flux/verify_collection_probe.py \
  --checkpoint /path/to/downloaded/model_0.pt \
  --receipt /path/to/trusted/local-receipt.json \
  --expected-label PROBE_your_unique_label
```

These are user-supplied paths and a label, not claims about an existing task.
Success emits `status=file_integrity_verified` but always retains
`platform_origin_verified=false`. This is only the file-integrity part of the
acceptance procedure above, never permission to deploy or start full training.

Ten additional offline verifier tests cover successful validation, wrong hash,
wrong size, wrong label, old training identities, missing synthetic markers,
nonzero/wrong-shape tensors, and nonzero CLI exit status. Run with:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  python tests/native_collection/test_verify_probe.py
```

Tests create uniquely named synthetic files under `logs/verifier_cpu_tests/`
(or `PROBE_TEST_ROOT` if set); they do not publish files or create platform tasks.

## Review and execution boundaries

This PR does not edit a platform task, choose compute, authorize spend, start
training, merge itself, or change the original branch. Real platform collection,
post-exit download, robot/simulator behavior and finished-worker recovery remain
unverified. Existing-worker recovery and SDK contract questions should be taken
to platform support independently.