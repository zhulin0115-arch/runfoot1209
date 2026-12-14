"""Bounded diagnostic A/B runner. No network, submission, training or retries."""
import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

CASES = ('A_minimal_app', 'B_v11_P')
CHECKPOINT_SHA = 'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'


def read(path):
    return json.loads(Path(path).read_text())


def receipt_check(out, case, baseline_root):
    out = Path(out)
    if (out / 'failure.json').exists() or (out / 'secondary-failure.json').exists():
        raise ValueError('Worker failure receipt present')
    if not (out / 'shutdown-returned.json').is_file():
        raise ValueError('App close-return receipt missing')
    if read(out / 'exit-ready.json') != {'normal_exit': True, 'ppo_updates': 0}:
        raise ValueError('Invalid exit-ready receipt')
    marks = [json.loads(line) for line in (out / 'exit-probe.jsonl').read_text().splitlines()]
    expected_phases = ['session_close_enter', 'session_close_returned',
                       'session_run_returned', 'worker_main_returned', 'python_atexit_reached']
    phases = [row.get('phase') for row in marks if row.get('phase') in expected_phases]
    if phases != expected_phases or any(row.get('case') != case for row in marks):
        raise ValueError('Exit-phase observations missing, reordered or wrong case')
    if any(row.get('returncode') != 0 for row in marks
           if row.get('phase') in ('session_run_returned', 'worker_main_returned')):
        raise ValueError('Worker return markers not successful')
    flags = read(out / 'shutdown-request-readback.json')
    if flags.get('configuration_readback_verified') is not True or any(
            flags.get(k) is not False for k in ('requested_fast_shutdown',
                'observed_python_fast_shutdown', 'observed_native_fast_shutdown')):
        raise ValueError('Shutdown flags not verified False')
    if case == 'A_minimal_app':
        if read(out / 'completion.json') != {
                'schema': 'minimal_app_control_v1', 'complete': True,
                'robot_loaded': False, 'policy_loaded': False, 'training_updates': 0,
                'quality_evaluation': False}:
            raise ValueError('Invalid minimal control completion')
    elif case == 'B_v11_P':
        sys.path.insert(0, str(baseline_root))
        from worker_runtime import validate_completion
        receipt = validate_completion(out, ['smoke_P'])
        if receipt.get('smoke_only') is not True:
            raise ValueError('B is not a smoke-only result')
    else:
        raise ValueError('Unknown diagnostic case')


def fault_excerpt(out):
    path = Path(out) / 'python-fault.log'
    if not path.is_file():
        return {'present': False, 'bytes': 0, 'tail': ''}
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 24000))
        text = stream.read(24000).decode('utf-8', errors='replace')
    return {'present': True, 'bytes': path.stat().st_size, 'tail': text}


def run_child(command, cwd, out, deadline, case, baseline_root):
    if time.time() >= deadline:
        raise TimeoutError('Child deadline already exhausted')
    child = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    # The child's stdout/stderr are inherited so the platform sees them LIVE.
    # Fault output is also kept in an independently opened, persistent file.
    timed_out = False
    try:
        try:
            code = child.wait(timeout=max(.01, deadline - time.time()))
        except subprocess.TimeoutExpired:
            timed_out = True
            child.kill()  # Only the child process created immediately above.
            code = child.wait(timeout=5)
    finally:
        # Address ONLY the process group explicitly created by this function;
        # remove any native helper children as well, on timeout/error/normal exit.
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if child.poll() is None:
            child.wait(timeout=5)
    row = {'case': case, 'returncode': code, 'timed_out': timed_out,
           'clean_exit_verified': False, 'validation_error': None,
           'fault_log': fault_excerpt(out)}
    if not timed_out and code == 0:
        try:
            receipt_check(out, case, baseline_root)
            row['clean_exit_verified'] = True
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            row['validation_error'] = str(exc)
    print(json.dumps({'event': 'ab_child_exited', **row}), flush=True)
    return row


def run_comparison(*, commands, baseline_root, out, deadline, run_one=run_child, clock=time.time):
    if tuple(commands) != CASES:
        raise ValueError('Require exactly ordered A then B; no duplicate cases')
    if not math.isfinite(deadline) or deadline - clock() > 300:
        raise ValueError('Invalid shared absolute deadline')
    out = Path(out)
    rows = []
    for case in CASES:
        now = clock()
        # Preserve >=65s for B after A; leave final 15s for aggregation/upload.
        child_deadline = min(now + 90, deadline - 65) if case == CASES[0] else deadline - 15
        if child_deadline - now < 30:
            rows.append({'case': case, 'attempted': False, 'reason': 'insufficient_budget',
                         'clean_exit_verified': False})
            break
        child_out = out / case
        child_out.mkdir(parents=True, exist_ok=False)
        command = list(commands[case]) + ['--output-dir', str(child_out),
                                         '--deadline-unix', str(child_deadline)]
        print(json.dumps({'event': 'ab_child_started', 'case': case,
                          'absolute_deadline_unix': child_deadline}), flush=True)
        try:
            row = run_one(command, baseline_root, child_out, child_deadline, case, baseline_root)
            row['attempted'] = True
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            row = {'case': case, 'attempted': True, 'clean_exit_verified': False,
                   'execution_error': type(exc).__name__ + ': ' + str(exc)}
        if row.get('case') != case:
            raise ValueError('Child result identity mismatch')
        rows.append(row)
        # Expected A failure does NOT erase it or count as a pass. B is an
        # independent diagnostic observation, not an automatic retry of A.
    observed = len(rows) == 2 and all(row.get('attempted') is True for row in rows)
    complete = observed and all(row.get('clean_exit_verified') is True for row in rows)
    if clock() >= deadline:
        complete = False
    result = {'schema': 'native_exit_ab_v1', 'diagnostic_only': True,
              'diagnostic_observations_collected': observed,
              'all_native_exits_verified': complete, 'quality_evaluation': False,
              'training_updates': 0, 'automatic_retries': 0,
              'candidate_promoted': False, 'cases': rows}
    (out / 'ab-result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'event': 'ab_diagnostic_result', **result}), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-native', action='store_true')
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--input-archive', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    args = parser.parse_args(argv)
    if not args.execute_native:
        raise ValueError('CPU preparation only: explicit execution switch absent')
    if not re.fullmatch(r'TASK_\d{8}_\d+', args.task_id):
        raise ValueError('Invalid task identity')
    if not math.isfinite(args.deadline_unix) or not 95 < args.deadline_unix - time.time() <= 300:
        raise ValueError('Insufficient or invalid submission-relative deadline')
    def deadline_reached(*unused):
        raise TimeoutError('Shared absolute task deadline reached; no retry')
    previous = signal.signal(signal.SIGALRM, deadline_reached)
    signal.alarm(max(1, int(args.deadline_unix - time.time())))
    try:
        return execute(args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def execute(args):
    sys.path.insert(0, str(args.baseline_root.resolve()))
    from task_entry import verify_package
    verify_package(args.baseline_root.resolve())
    if args.checkpoint.is_symlink() or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('Original11432 checkpoint mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from staged_input_verification import InputProgress, unpack_original
    inputs = args.input_archive.resolve().parent / 'native-exit-ab-inputs' / args.task_id
    inputs.parent.mkdir(parents=True, exist_ok=True)
    progress = InputProgress(lambda event, **kw: print(json.dumps({'event': event, **kw}), flush=True))
    unpack_original(args.input_archive, inputs, progress,
                    '3c17260db38b9895f5fdc1fd2ecd17b8cb2937e120b1e3d2176a915b7221e72b',
                    '0b3857ecd95a59e720b56645081dbcf2e023fbf3ce977c80cdd6e63492893b5a')
    base = [sys.executable, '-u', str(Path(__file__).with_name('control_worker.py')),
            '--execute-native', '--baseline-root', str(args.baseline_root.resolve())]
    commands = {
        CASES[0]: base + ['--case', CASES[0]],
        CASES[1]: base + ['--case', CASES[1], '--input-dir', str(inputs),
                         '--checkpoint', str(args.checkpoint.resolve())],
    }
    result = run_comparison(commands=commands, baseline_root=args.baseline_root.resolve(),
                            out=args.output_dir, deadline=args.deadline_unix)
    return 0 if result['all_native_exits_verified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())