"""Read-only shadow diagnostics. No reward functions are re-evaluated.

Phase is the command phase at action time, not a task-success label. Native
manager caches are copied before auto-reset; only cached contributions that
reconcile with the native total are accumulated. CPU tests do not establish
IsaacLab/CUDA compatibility or wall-clock budget neutrality.
"""
import torch

PHASES = ('straight_ramp', 'straight_hold', 'step_approach', 'step_hold',
          'step_brake_stand', 'ramp_approach', 'ramp_hold', 'ramp_brake',
          'ramp_stand', 'turn_approach', 'left_turn', 'right_turn',
          'turn_release_stand', 'unknown')
COLUMNS = ('env_steps', 'raw_reward_sum', 'clipped_reward_sum', 'negative_total_count',
           'upper_clipped_count', 'non_timeout_terminations', 'truncations',
           'unclassified_endings', 'initial_survivor_env_steps', 'episode_ends',
           'termination_and_timeout', 'clip_contract_mismatches', 'nonfinite_rewards',
           'phase_entries', 'initial_survivor_phase_entries', 'ended_episode_seconds_sum')


def phase_ids(t, cohort, ramp):
    p = torch.full_like(cohort, 13)
    p = torch.where(cohort == 0, torch.where(t < 6, 0, 1), p)
    for is_ramp, approach, hold, brake, stand in ((False, 2, 3, 4, 4), (True, 5, 6, 7, 8)):
        local = torch.where(t < 6, approach, torch.where(t < 10, hold,
                            torch.where(t < 14, brake, stand)))
        p = torch.where((cohort == 1) & (ramp == is_ramp), local, p)
    turn = torch.where(t < 4, 9, torch.where(t < 9, 10, torch.where(t < 14, 11, 12)))
    return torch.where(cohort == 2, turn, p).long()


class RewardDiagnostics:
    def __init__(self, env, curriculum, event, upper=100.):
        self.env, self.curriculum, self.event = env, curriculum, event
        self.upper = upper
        self.n, self.device = env.num_envs, env.device
        self.names = list(env.reward_manager.active_terms)
        self.cause_names = list(env.termination_manager.active_terms)
        self.cause_timeouts = [bool(env.termination_manager.get_term_cfg(k).time_out) for k in self.cause_names]
        self.history = []
        self.enabled, self.active, self.stage = True, False, 'inactive'
        self.pending = None
        self._clear()

    def _clear(self):
        z = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=self.device)
        self.stats = z(len(PHASES), len(COLUMNS))
        self.components = z(len(PHASES), len(self.names))
        self.term_counts = z(len(PHASES))
        self.causes = z(len(PHASES), len(self.cause_names))
        self.unit_counts = z(3)  # already dt-integrated, rate*dt, unavailable
        self.initial_alive = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.chain = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.last_phase = torch.full_like(self.chain, -1)
        self.chain_completed = z(1)
        self.steps = 0

    def emit(self, name, **fields):
        self.history.append({'event': name, **fields})
        try:
            self.event(name, **fields)
        except Exception:
            # A diagnostic sink failure must not stop or retry a native step.
            self.enabled = False

    def disable(self, exc):
        self.enabled = False
        self.pending = None
        self.emit('training_diagnostics_disabled', training_phase=self.stage,
                  error_type=type(exc).__name__, message=str(exc)[:240])

    def begin(self, stage):
        self.active = False
        try:
            self._clear()
            self.stage, self.pending, self.active = stage, None, True
        except Exception as exc:
            self.disable(exc)

    def before_step(self):
        t = self.env.episode_length_buf.detach().clone() * self.env.step_dt
        c = self.curriculum
        self.pending = {'phase': phase_ids(t, c.cohort, c.ramp_stop),
                        'episode_seconds_after_step': t + self.env.step_dt,
                        'command': c.command.vel_command_b.detach().clone()}

    def capture_reward(self, result):
        self.pending['raw'] = result.detach().clone()
        cached = getattr(self.env.reward_manager, '_step_reward', None)
        self.pending['terms'] = cached.detach().clone() if torch.is_tensor(cached) else None

    def capture_termination(self):
        m = self.env.termination_manager
        self.pending.update(terminated=m.terminated.detach().clone(), timeout=m.time_outs.detach().clone(),
                            causes=torch.stack([m.get_term(k).detach().clone() for k in self.cause_names], dim=-1)
                            if self.cause_names else torch.zeros(self.n, 0, device=self.device, dtype=torch.bool))

    def after_step(self, output):
        v = self.pending
        raw, clipped, done = v['raw'], output[1].detach(), output[2].bool()
        p, term, timeout = v['phase'], v['terminated'].bool(), v['timeout'].bool()
        # GPU reductions remain tensors until the infrequent flush/export.
        finite = torch.isfinite(raw) & torch.isfinite(clipped)
        mismatch = (~torch.isclose(clipped, raw.clamp(0., self.upper), rtol=1e-6, atol=1e-7)) | (done != (term | timeout))
        cols = (torch.ones_like(raw), torch.where(finite, raw, 0.), torch.where(finite, clipped, 0.),
                raw < 0, raw > self.upper, term & ~timeout, timeout, done & ~v['causes'].any(-1),
                self.initial_alive, done, term & timeout, mismatch, ~finite,
                p != self.last_phase, (p != self.last_phase) & self.initial_alive,
                torch.where(done, v['episode_seconds_after_step'], 0.))
        self.stats.index_add_(0, p, torch.stack([x.double() for x in cols], dim=-1))
        self.causes.index_add_(0, p, (v['causes'].bool() & done[:, None]).double())
        terms = v['terms']
        if terms is not None and terms.shape == (self.n, len(self.names)):
            direct = torch.isclose(terms.sum(-1), raw, rtol=2e-4, atol=2e-6).all()
            rate = torch.isclose(terms.sum(-1) * self.env.step_dt, raw, rtol=2e-4, atol=2e-6).all()
            valid = direct | rate
            values = terms * torch.where(direct, 1., float(self.env.step_dt))
            self.components.index_add_(0, p, torch.where(valid, values, 0.).double())
            self.term_counts.index_add_(0, p, torch.ones_like(raw, dtype=torch.float64) * valid)
            self.unit_counts += torch.stack((direct, ~direct & rate, ~valid)).double() * self.n
        else:
            self.unit_counts[2] += self.n
        # Ordered *issued requests* only; each episode has at most one completion.
        cmd = v['command']
        q = self.chain
        start = (p == 1) & (cmd[:, 0] >= 2.4)
        brake = (p == 4) | (p == 7)
        stand = ((p == 4) | (p == 8)) & (cmd[:, 0].abs() <= .05)
        left, right, release = (p == 10) & (cmd[:, 2] > .1), (p == 11) & (cmd[:, 2] < -.1), p == 12
        updated = q.clone()
        for i, mask in enumerate((start, brake, stand, left, right, release)):
            updated = torch.where((q == i) & mask, i + 1, updated)
        self.chain_completed += ((q < 6) & (updated == 6)).sum()
        self.chain = torch.where(done, 0, updated)
        self.initial_alive &= ~done
        self.last_phase = torch.where(done, -1, p)
        self.steps += 1
        self.pending = None

    def export(self):
        return {'enabled_at_end': self.enabled, 'training_phase': self.stage, 'env_steps': self.steps * self.n,
                'phase_names': list(PHASES), 'phase_total_columns': list(COLUMNS),
                'phase_totals': self.stats.cpu().tolist(), 'weighted_term_names': self.names,
                'weighted_term_sums': self.components.cpu().tolist(),
                'weighted_term_valid_env_steps': self.term_counts.cpu().tolist(),
                'term_unit_sample_counts': dict(zip(('dt_integrated', 'rate_times_dt', 'unavailable'), self.unit_counts.cpu().tolist())),
                'termination_cause_names': self.cause_names, 'timeout_terms': self.cause_timeouts,
                'termination_cause_counts': self.causes.cpu().tolist(),
                'ordered_issued_chain_completed': int(self.chain_completed.item()),
                'coverage_caveat': 'Exposure/ordered requests are not physical task success; causes may overlap.',
                'events': list(self.history)}

    def safe_export(self):
        try:
            return self.export()
        except Exception as exc:
            self.disable(exc)
            return {'enabled_at_end': False, 'events': list(self.history)}

    def safe_flush(self, completed_updates, final=False):
        try:
            data = self.export()
            for i, (phase, row) in enumerate(zip(PHASES, data['phase_totals'])):
                n = int(row[0])
                if not n:
                    continue
                common = dict(training_phase=self.stage, completed_updates=completed_updates,
                              phase=phase, cumulative=True, final=final)
                self.emit('reward_phase_diagnostic', **common, **dict(zip(COLUMNS, row)),
                          raw_mean=row[1]/n if row[12] == 0 else None,
                          clipped_mean=row[2]/n if row[12] == 0 else None,
                          negative_fraction=row[3]/n, upper_clipped_fraction=row[4]/n)
                valid = int(data['weighted_term_valid_env_steps'][i])
                self.emit('reward_term_diagnostic', **common, reconciled_env_steps=valid, unavailable_env_steps=n-valid,
                          weighted_term_sums=dict(zip(self.names, data['weighted_term_sums'][i])))
                self.emit('termination_cause_diagnostic', **common,
                          overlapping_counts=dict(zip(self.cause_names, data['termination_cause_counts'][i])),
                          timeout_terms=dict(zip(self.cause_names, self.cause_timeouts)))
            self.emit('training_diagnostic_status', training_phase=self.stage, completed_updates=completed_updates,
                      cumulative=True, final=final, diagnostics_enabled=self.enabled,
                      env_steps=self.steps*self.n, ordered_issued_chain_completed=data['ordered_issued_chain_completed'],
                      term_unit_sample_counts=data['term_unit_sample_counts'], coverage_caveat=data['coverage_caveat'])
        except Exception as exc:
            self.disable(exc)


def install_reward_diagnostics(wrapped, env, curriculum, event):
    """Original compute/step exceptions propagate unchanged; diagnostic failures fail open."""
    probe = RewardDiagnostics(env, curriculum, event, upper=wrapped.clip_reward)
    reward, termination, step = env.reward_manager.compute, env.termination_manager.compute, wrapped.step

    def reward_compute(*args, **kwargs):
        result = reward(*args, **kwargs)
        if probe.enabled and probe.active and probe.pending is not None:
            try:
                probe.capture_reward(result)
            except Exception as exc:
                probe.disable(exc)
        return result

    def termination_compute(*args, **kwargs):
        result = termination(*args, **kwargs)
        if probe.enabled and probe.active and probe.pending is not None:
            try:
                probe.capture_termination()
            except Exception as exc:
                probe.disable(exc)
        return result

    def observed_step(*args, **kwargs):
        if probe.enabled and probe.active:
            try:
                probe.before_step()
            except Exception as exc:
                probe.disable(exc)
        try:
            result = step(*args, **kwargs)
        except BaseException:
            probe.pending = None
            raise
        if probe.enabled and probe.active and probe.pending is not None:
            try:
                probe.after_step(result)
            except Exception as exc:
                probe.disable(exc)
        return result

    def uninstall():
        probe.active = False
        env.reward_manager.compute, env.termination_manager.compute, wrapped.step = reward, termination, step

    try:
        env.reward_manager.compute = reward_compute
        env.termination_manager.compute = termination_compute
        wrapped.step = observed_step
    except Exception:
        uninstall()
        raise
    probe.uninstall = uninstall
    return probe