"""Tiny CPU subprocess fixture. Never imports a simulator or model."""
import argparse
import hashlib
import os
from pathlib import Path
from worker_runtime import WorkerSession, atomic_json


class FakeApp:
    def __init__(self, mode):
        self.mode = mode
        self.config = {'fast_shutdown': True}

    def close(self):
        if self.mode in ('hard_exit_zero', 'body_error_hard_exit'):
            os._exit(0)
        if self.mode == 'systemexit_zero':
            raise SystemExit(0)
        if self.mode == 'raise_close':
            raise RuntimeError('CPU fake close error')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=(
        'normal_return', 'hard_exit_zero', 'systemexit_zero', 'raise_close',
        'body_error_hard_exit', 'missing_completion', 'marker_write_error'))
    args = parser.parse_args()
    out = args.output_dir
    session = WorkerSession(out)
    session.app = FakeApp(args.mode)
    session.case = 'fixture'

    def body():
        if args.mode == 'body_error_hard_exit':
            raise ValueError('CPU primary body error')
        if args.mode == 'missing_completion':
            return
        payload = b'CPU fixture, not a policy result'
        (out / 'fixture.pt').write_bytes(payload)
        atomic_json(out / 'case-summaries.json', [{'id': 'fixture', 'valid': True}])
        atomic_json(out / 'completion.json', {
            'complete': True, 'cases': 1, 'ppo_updates': 0,
            'checkpoint_unchanged': True, 'retained_iteration': 11432,
            'candidate_promoted': False,
            'case_files': [{'id': 'fixture', 'name': 'fixture.pt', 'bytes': len(payload),
                            'sha256': hashlib.sha256(payload).hexdigest()}]})

    if args.mode == 'marker_write_error':
        import worker_runtime
        original = worker_runtime.atomic_json

        def fail_marker(path, value):
            if Path(path).name == 'exit-ready.json':
                raise OSError('CPU fake receipt write failure')
            return original(path, value)
        worker_runtime.atomic_json = fail_marker
    return session.run(body)


if __name__ == '__main__':
    raise SystemExit(main())