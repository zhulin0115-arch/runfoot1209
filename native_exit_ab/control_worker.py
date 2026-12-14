"""Native-only child entry. Importing this file performs no native work."""
import argparse
import json
import sys
import time
from pathlib import Path

from exit_probe import ExitProbe, instrumented_session


def run_minimal(session, out, probe):
    session.set_phase('app_launcher_import')
    from isaaclab.app import AppLauncher
    from graceful_shutdown_request import request_graceful_shutdown, verify_graceful_shutdown
    from worker_runtime import atomic_json
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    arguments = parser.parse_args(['--headless', '--device', 'cuda:0'])
    request_graceful_shutdown(arguments)
    session.set_phase('app_start')
    session.app = AppLauncher(arguments).app
    probe.rearm('after_app_start')
    import carb.settings
    flags = verify_graceful_shutdown(session.app,
                                    carb.settings.get_settings().get('/app/fastShutdown'))
    atomic_json(out / 'shutdown-request-readback.json', flags)
    session.emit('shutdown_request_readback', **flags)
    atomic_json(out / 'completion.json', {
        'schema': 'minimal_app_control_v1', 'complete': True,
        'robot_loaded': False, 'policy_loaded': False, 'training_updates': 0,
        'quality_evaluation': False,
    })


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-native', action='store_true')
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--case', choices=['A_minimal_app', 'B_v11_P'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args(argv)
    if not args.execute_native:
        raise ValueError('Explicit native execution switch required; CPU preparation does not grant it')
    if not 15 < args.deadline_unix - time.time() <= 300:
        raise ValueError('Need a future absolute deadline within 300s')
    if args.case == 'B_v11_P' and not all((args.input_dir, args.checkpoint)):
        raise ValueError('B requires pinned staged inputs and original checkpoint')
    sys.path.insert(0, str(args.baseline_root.resolve()))
    # Same complete package verification as v11; no simulator imports here.
    from task_entry import verify_package
    verify_package(args.baseline_root.resolve())
    probe = ExitProbe(args.output_dir, args.case)
    import worker_runtime
    Session = instrumented_session(worker_runtime.WorkerSession, probe)
    if args.case == 'A_minimal_app':
        session = Session(args.output_dir)
        code = session.run(lambda: run_minimal(session, args.output_dir, probe))
    else:
        # Additive exit observation only; original frozen worker and policy are
        # imported unchanged. Its own parser, hashes, flags and checks still run.
        worker_runtime.WorkerSession = Session
        import frozen_worker
        sys.argv = [str(args.baseline_root / 'frozen_worker.py'),
                    '--input-dir', str(args.input_dir), '--checkpoint', str(args.checkpoint),
                    '--output-dir', str(args.output_dir),
                    '--deadline-unix', str(args.deadline_unix), '--case-id', 'smoke_P',
                    '--headless', '--device', 'cuda:0']
        code = frozen_worker.main()
    probe.mark('worker_main_returned', returncode=code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())