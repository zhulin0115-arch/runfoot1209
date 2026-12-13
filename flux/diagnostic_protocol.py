"""Four-update compatibility check only; never a formal training entry."""
import copy
import time
import torch
from ppo_update_guard import install_update_guard, same_state
from rollout_integrity import install_rollout_integrity
from reward_diagnostics import install_reward_diagnostics

UPDATES_PER_CASE = 2
CASES = ('diagnostics_off', 'diagnostics_on')
TOTAL_UPDATE_CAP = 4


def install_update_cap(algorithm):
    original = algorithm.update
    count = {'attempted': 0, 'completed': 0}
    def bounded_update(*args, **kwargs):
        if count['attempted'] >= UPDATES_PER_CASE:
            raise RuntimeError('Diagnostic-only optimizer update cap reached')
        count['attempted'] += 1
        result = original(*args, **kwargs)
        count['completed'] += 1
        return result
    algorithm.update = bounded_update
    return count


def cpu_state(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_state(v) for v in obj)
    return copy.deepcopy(obj)


def run_diagnostic_cases(*, wrapped, env, curriculum, loaded, agent, Runner,
                         event, out, worker_deadline):
    class DiagnosticRunner(Runner):
        def save(self, *args, **kwargs):
            # Native runner's automatic saves cannot produce candidate models.
            self.suppressed_saves += 1
        def log(self, locs, **kwargs):
            self.completed = locs['it'] - 11432 + 1
            if not 1 <= self.completed <= UPDATES_PER_CASE:
                raise RuntimeError('Diagnostic runner exceeded case limit')
            super().log(locs, **kwargs)
            row = {'case': self.case, 'completed_updates': self.completed,
                   'collection_s': float(locs['collection_time']), 'learn_s': float(locs['learn_time']),
                   'learning_rate': float(self.alg.learning_rate)}
            self.timing_rows.append(row)
            event('diagnostic_update_completed', **row)
            if time.time() >= worker_deadline - 45:
                raise RuntimeError('Diagnostic deadline reserve reached')

    rows = []
    probe = None
    reference_policy = reference_optimizer = None
    total = 0
    for case in CASES:
        if time.time() >= worker_deadline - 120:
            raise RuntimeError('Insufficient time for bounded diagnostic case')
        config = agent.to_dict()
        config.update(logger='tensorboard', save_interval=100000, device='cuda:0', empirical_normalization=False)
        config['algorithm'].update(learning_rate=5e-6, schedule='fixed')
        runner = DiagnosticRunner(wrapped, config, log_dir=str(out/case), device='cuda:0')
        runner.case, runner.completed, runner.suppressed_saves, runner.timing_rows = case, 0, 0, []
        runner.alg.policy.load_state_dict(loaded['model_state_dict'], strict=True)
        runner.alg.optimizer.load_state_dict(copy.deepcopy(loaded['optimizer_state_dict']))
        for group in runner.alg.optimizer.param_groups:
            group['lr'] = 5e-6
        runner.alg.learning_rate = 5e-6
        runner.current_learning_iteration = 11432
        if not same_state(cpu_state(runner.alg.policy.state_dict()), loaded['model_state_dict']):
            raise RuntimeError('Diagnostic initial policy mismatch')
        expected_optimizer = copy.deepcopy(loaded['optimizer_state_dict'])
        for group in expected_optimizer['param_groups']:
            group['lr'] = 5e-6
        if not same_state(cpu_state(runner.alg.optimizer.state_dict()), expected_optimizer):
            raise RuntimeError('Diagnostic initial optimizer mismatch')
        install_update_guard(runner.alg, event, case, expected_learning_rate=5e-6)
        install_rollout_integrity(runner.alg, event, case, out, snapshot=True)
        counts = install_update_cap(runner.alg)
        torch.manual_seed(43)
        env.seed(43)
        curriculum.reset_tracking()
        wrapped.reset()
        curriculum.update()
        if case == 'diagnostics_on':
            # Install after reset; the OFF case has zero diagnostic hooks.
            probe = install_reward_diagnostics(wrapped, env, curriculum, event)
            probe.begin(case)
        event('diagnostic_case_started', case=case, updates=UPDATES_PER_CASE,
              original_policy_and_optimizer_reloaded=True, formal_updates=0, seed=43)
        event('checkpoint_loaded', training_phase=case, iteration=11432, learning_rate=5e-6,
              optimizer_loaded=True, diagnostic_only=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            runner.learn(num_learning_iterations=UPDATES_PER_CASE, init_at_random_ep_len=False)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if counts != {'attempted': 2, 'completed': 2} or runner.completed != 2:
                raise RuntimeError('Did not complete exactly two diagnostic updates')
            total += counts['completed']
            if probe:
                probe.safe_flush(2, final=True)
                diagnostic = probe.safe_export()
            else:
                diagnostic = None
            state, optimizer = cpu_state(runner.alg.policy.state_dict()), cpu_state(runner.alg.optimizer.state_dict())
            row = {'case': case, 'updates': 2, 'learn_wall_s_excluding_final_diagnostic_flush': seconds,
                   'timing_rows': runner.timing_rows, 'automatic_model_saves_suppressed': runner.suppressed_saves}
            if reference_policy is None:
                reference_policy, reference_optimizer = state, optimizer
            else:
                row['final_policy_bitwise_equal_to_off'] = same_state(state, reference_policy)
                row['final_optimizer_bitwise_equal_to_off'] = same_state(optimizer, reference_optimizer)
                row['final_policy_max_abs_diff_to_off'] = max(float((state[k]-reference_policy[k]).abs().max()) for k in state)
                row['diagnostics'] = diagnostic
            rows.append(row)
            event('diagnostic_case_completed', **{k: v for k, v in row.items() if k not in ('diagnostics', 'timing_rows')})
        finally:
            if probe:
                probe.active = False
            if runner.writer is not None:
                runner.writer.flush()
                runner.writer.close()
    if total != TOTAL_UPDATE_CAP:
        raise RuntimeError('Diagnostic total update receipt mismatch')
    if probe:
        probe.uninstall()
    diagnostic = rows[1]['diagnostics']
    if not diagnostic or not diagnostic.get('enabled_at_end'):
        raise RuntimeError('GPU diagnostic collector disabled; compatibility not established')
    columns = diagnostic['phase_total_columns']
    totals = diagnostic['phase_totals']
    violations = sum(r[columns.index('clip_contract_mismatches')] + r[columns.index('nonfinite_rewards')] for r in totals)
    units = diagnostic['term_unit_sample_counts']
    reconciled = units['dt_integrated'] + units['rate_times_dt']
    observed = [name for name, r in zip(diagnostic['phase_names'], totals) if r[0] > 0]
    return {'completed': True, 'diagnostic_updates': total, 'formal_updates': 0, 'cases': rows,
            'collector_contract_passed': violations == 0, 'cached_terms_reconciled_env_steps': reconciled,
            'phase_labels_observed': observed, 'endings_observed': sum(r[columns.index('episode_ends')] for r in totals),
            'timing_ratio_on_to_off': rows[1]['learn_wall_s_excluding_final_diagnostic_flush']/rows[0]['learn_wall_s_excluding_final_diagnostic_flush'],
            'validation_caveat': 'Two updates per case; fixed OFF then ON order, simulator reset/warmup and CUDA nondeterminism confound comparisons. No stable timing, later-phase, physical-task-success or hardware-safety claim.',
            'candidate_promoted': False, 'retained_iteration': 11432, 'hardware_validated': False}