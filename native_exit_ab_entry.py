"""One bounded diagnostic task; no training, remote APIs, retries or promotion."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT_SHA = 'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'
CHECKPOINT_BYTES = 8183594


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot-task', required=True)
    parser.add_argument('--source-revision', required=True)
    parser.add_argument('--hard-deadline-unix', required=True, type=float)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'TASK_\d{8}_\d+', args.pilot_task):
        raise ValueError('Invalid task')
    if not re.fullmatch(r'[0-9a-f]{40}', args.source_revision):
        raise ValueError('Invalid revision')
    if not math.isfinite(args.hard_deadline_unix) or not 95 < args.hard_deadline_unix - time.time() <= 300:
        raise ValueError('Insufficient or invalid submission-relative 300s budget')
    root = Path(__file__).resolve().parent
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
        text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    if actual != args.source_revision:
        raise RuntimeError('Source commit mismatch')
    package = root / 'native_exit_ab'
    manifest = json.loads((package / 'source-manifest.json').read_text())
    for name, expected in manifest.items():
        path = package / name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink():
            raise ValueError('Unsafe diagnostic source path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Diagnostic source checksum mismatch')
    found = [path for path in (root / 'evaluation11432').rglob('*.pt')
        if not path.is_symlink() and path.is_file() and path.stat().st_size == CHECKPOINT_BYTES
        and hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT_SHA]
    if len(found) != 1:
        raise RuntimeError('Need unique original11432 native input')
    print(json.dumps({'event': 'ab_entry_verified', 'task_id': args.pilot_task,
        'source_commit': actual, 'deadline_unix': args.hard_deadline_unix,
        'diagnostic_only': True, 'training_updates': 0}), flush=True)
    sys.path.insert(0, str(package))
    import ab_compare
    return ab_compare.main(['--execute-native', '--baseline-root', str(root / 'native_smoke11432_v11'),
        '--task-id', args.pilot_task, '--input-archive', '/personal/pilot-inputs.tar.gz',
        '--checkpoint', str(found[0]), '--output-dir', str(root / 'logs/native-exit-ab' / args.pilot_task),
        '--deadline-unix', str(args.hard_deadline_unix)])


if __name__ == '__main__':
    raise SystemExit(main())