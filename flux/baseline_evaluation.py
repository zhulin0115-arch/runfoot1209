"""Opt-in original-policy evaluation only; no training or new policy checkpoint."""
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import torch


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype
                and bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
                and torch.equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def run_baseline_evaluation(*, runner, evaluate, out, checkpoint, expected_input_sha,
                            worker_deadline, event, writer_factory, clock=time):
    out, checkpoint = Path(out).resolve(), Path(checkpoint).resolve()
    if checkpoint.is_relative_to(out):
        raise RuntimeError('Original evaluation input must stay outside outputs')
    if runner.completed != 0 or runner.current_learning_iteration != 10500:
        raise RuntimeError('Evaluation requires the freshly loaded original baseline')
    result_path, completion_path = out/'baseline_evaluation.json', out/'completion.json'
    if result_path.exists() or completion_path.exists():
        raise RuntimeError('Refuse existing evaluation outputs')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_input_sha:
        raise RuntimeError('Wrong original evaluation checkpoint')
    if worker_deadline-clock.time() < 400:
        raise RuntimeError('Insufficient evaluation and output reserve')
    model_before = copy.deepcopy(runner.alg.policy.state_dict())
    optimizer_before = copy.deepcopy(runner.alg.optimizer.state_dict())
    if not model_before or not _same(model_before, model_before) or not _same(optimizer_before, optimizer_before):
        raise RuntimeError('Invalid original policy or optimizer state')

    def forbidden(*args, **kwargs):
        raise RuntimeError('Training is forbidden in baseline evaluation')

    guarded = [(runner, 'learn'), (runner.alg, 'update'), (runner.alg.optimizer, 'step')]
    originals = [(obj, name, getattr(obj, name)) for obj, name in guarded]
    for obj, name, method in originals:
        setattr(obj, name, forbidden)
    writer = None
    try:
        writer = writer_factory()
        event('baseline_evaluation_started', updates=0, evaluation_seed=4242,
              original_baseline=True, not_for_deployment=True)
        rows = evaluate('baseline10500')
        if len(rows) != 3 or [r.get('command_mps') for r in rows] != [2.5, 2.85, 3.25]:
            raise RuntimeError('Incomplete or unexpected evaluation speed grid')
        for row in rows:
            if row.get('phase') != 'baseline10500' or row.get('num_envs') != 4096:
                raise RuntimeError('Wrong evaluation phase or environment count')
            survived = row.get('survived_18s')
            terminated = row.get('terminated_or_truncated_18s')
            if (not isinstance(survived, int) or not isinstance(terminated, int)
                    or min(survived, terminated) < 0 or survived + terminated != 4096):
                raise RuntimeError('Invalid evaluation survival accounting')
            required = ('mean_vx_survivor_samples', 'mean_tilt_rad_survivor_samples',
                        'pair_contact_events_control_sampled', 'pair_contact_duration_control_sampled_s',
                        'valid_sample_count', 'contact_sampling_dt_s', 'force_threshold_N')
            if any(k not in row for k in required):
                raise RuntimeError('Missing evaluation metrics')
            if row['contact_sampling_dt_s'] != 0.01 or row['force_threshold_N'] != 1.0:
                raise RuntimeError('Changed evaluation sampling or threshold')
            for value in row.values():
                if isinstance(value, (float, int)) and not math.isfinite(value):
                    raise RuntimeError('Nonfinite evaluation metric')
        if (runner.completed != 0 or runner.current_learning_iteration != 10500
                or not _same(model_before, runner.alg.policy.state_dict())
                or not _same(optimizer_before, runner.alg.optimizer.state_dict())):
            raise RuntimeError('Evaluation mutated original policy or optimizer')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_input_sha:
            raise RuntimeError('Original evaluation checkpoint changed')
        if clock.time() >= worker_deadline-120:
            raise RuntimeError('Evaluation exceeded completion reserve')
        for row in rows:
            speed_step = round(row['command_mps']*100)
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar('BaselineEval/'+key, value, speed_step)
            writer.flush()
        writer.add_scalar('BaselineEval/ppo_updates', 0, 0)
        writer.flush()
        result = {'completed': True, 'updates': 0, 'original_baseline': True,
                  'evaluation_seed': 4242, 'num_envs': 4096, 'not_for_deployment': True,
                  'input_unchanged': True, 'model_unchanged': True, 'optimizer_unchanged': True,
                  'checkpoint_sha256': expected_input_sha, 'evaluations': rows,
                  'chart_step_definition': 'round(command_mps * 100), not a PPO iteration',
                  'note': 'Re-measured baseline, not recovery of original training-task baseline records.'}
        with result_path.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        with completion_path.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        event('baseline_evaluation_completed', **result)
        return result
    finally:
        for obj, name, method in originals:
            setattr(obj, name, method)
        if writer is not None:
            writer.close()