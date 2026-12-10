"""Two-update simulator plumbing check; never a quality or deployment approval.

Called only after the normal input/interface/CUDA/contact/load guards in pilot.py.
No platform APIs, task creation, automatic retries or original-input writes.
"""
import hashlib
import io
import json
from pathlib import Path
import time

import torch


def _same_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        return (isinstance(actual, torch.Tensor) and actual.dtype == expected.dtype
                and actual.shape == expected.shape
                and bool(torch.isfinite(actual).all())
                and torch.equal(actual.cpu(), expected.detach().cpu()))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_same_state(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, (list, tuple)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(_same_state(a, b) for a, b in zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def run_two_update_smoke(*, runner, wrapped, env, out, checkpoint,
                         expected_input_sha, worker_deadline, event, clock=time):
    """Fail closed unless exactly two updates and both local saves verify.

    clock is injectable for CPU regression tests, not a CLI override. The parent
    process owns the 900-second signal deadline and its child watchdog. Neither
    is a guarantee of GPU billing release or a platform upload-drain contract.
    """
    out, checkpoint = Path(out).resolve(), Path(checkpoint).resolve()
    if checkpoint.is_relative_to(out):
        raise RuntimeError('Smoke input must be outside the output tree')
    if runner.completed != 0 or runner.current_learning_iteration != 10500:
        raise RuntimeError('Smoke requires the freshly loaded baseline')
    final_path = out/'final_checkpoint.pt'
    native_path = Path(runner.log_dir)/'model_10502.pt'
    completion_path = out/'completion.json'
    if not native_path.resolve().is_relative_to(out):
        raise RuntimeError('Smoke native save must stay inside the output tree')
    if any(path.exists() for path in (final_path, native_path, completion_path)):
        raise RuntimeError('Smoke output already exists; refuse to overwrite')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_input_sha:
        raise RuntimeError('Smoke baseline SHA256 mismatch before training')
    runner.train_deadline = worker_deadline-180
    if runner.train_deadline-clock.time() < 90:
        raise RuntimeError('Insufficient smoke deadline reserve')
    event('training_smoke_started', smoke_only=True, max_updates=2,
          quality_evaluation_performed=False, not_for_deployment=True,
          platform_download_verified=False)
    torch.manual_seed(42)
    env.seed(42)
    wrapped.reset()
    command = env.command_manager.get_term('base_velocity')
    command.reset(torch.arange(env.num_envs, device=env.device))
    event('training_started', num_envs=env.num_envs, max_updates=2,
          soft_deadline=runner.train_deadline, smoke_only=True)
    # A soft stop/exception propagates: partial updates are NOT a smoke pass.
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    if runner.completed != 2:
        raise RuntimeError('Smoke did not complete exactly two PPO updates')
    if clock.time() >= runner.train_deadline:
        raise RuntimeError('Smoke training deadline exceeded')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_input_sha:
        raise RuntimeError('Smoke original input changed')
    infos = {'smoke_only': True, 'not_for_deployment': True,
             'quality_evaluation_performed': False}
    runner.current_learning_iteration = 10502
    model_state = runner.alg.policy.state_dict()
    optimizer_state = runner.alg.optimizer.state_dict()
    if not model_state or not optimizer_state.get('state'):
        raise RuntimeError('Smoke model or updated optimizer state is empty')
    receipts = []
    for path in (final_path, native_path):
        runner.save(str(path), infos=infos)
        # Hash and weights-only-load the same bytes; do not assume serializations
        # at two different filenames have identical bytes or hashes.
        data = path.read_bytes()
        saved = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if (saved.get('iter') != 10502 or saved.get('infos') != infos
                or not _same_state(saved.get('model_state_dict'), model_state)
                or not _same_state(saved.get('optimizer_state_dict'), optimizer_state)):
            raise RuntimeError('Smoke checkpoint state/load verification failed')
        receipt = {'file': str(path.relative_to(out)), 'bytes': len(data),
                   'sha256': hashlib.sha256(data).hexdigest(), 'local_load_verified': True,
                   'platform_download_verified': False}
        receipts.append(receipt)
        event('smoke_checkpoint_local_saved', **receipt)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_input_sha:
        raise RuntimeError('Smoke original input changed during save')
    if runner.writer is not None:
        runner.writer.flush()
    completion = dict(infos, completed=True, updates=2, seed=42,
                      input_unchanged=True, checkpoints=receipts,
                      platform_download_verified=False,
                      note='Simulator plumbing only; no model-quality or hardware-safety claim.')
    with completion_path.open('x') as stream:
        json.dump(completion, stream, indent=2)
    event('training_smoke_completed', **completion)
    return completion