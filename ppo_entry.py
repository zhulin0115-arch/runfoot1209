"""Paired evaluation-only entry: original and candidate policies, 4096 environments.

No runtime cloning, package installation, checkpoint edits, or automatic retries.
"""
import json
import sys
from pathlib import Path

print(json.dumps({"event": "slim_personal_entry_entered"}), flush=True)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "flux"))
import argparse
import re
import personal_bootstrap as bootstrap


def diagnostics(task):
    log = bootstrap.OUTPUT_ROOT / task / "worker.log"
    if not log.is_file():
        return
    from collections import deque
    with log.open(errors="replace") as stream:
        lines = list(deque(stream, maxlen=80))
    errors = []
    for line in lines:
        if re.search(r'Traceback|Error:|Exception:|File "|CUDA out of memory', line):
            line = re.sub(r"https?://\S+", "[URL_REDACTED]", line.strip())
            line = re.sub(r"(?i)((?:token|password|secret|api[_-]?key)\s*[=:]\s*)\S+", r"\1[REDACTED]", line)
            line = re.sub(r"\b(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)\b", "[REDACTED]", line)
            errors.append(line[:700])
    print(json.dumps({"event": "slim_child_diagnostics", "error_signature": errors[-25:]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-task", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument('--checkpoint-manifest-url',required=True)
    parser.add_argument('--smoke-two-updates',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.smoke_two_updates:
        raise RuntimeError('Evaluation-only entry does not support training smoke mode')
    if not re.fullmatch(r"TASK_\d{8}_\d+", args.pilot_task):
        raise RuntimeError("Invalid task identity")
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        raise RuntimeError("Invalid source identity")
    sys.argv = [str(ROOT / "flux/personal_bootstrap.py"), "--task-id", args.pilot_task,
                "--expected-commit", args.source_revision, "--num-envs", "4096",
                '--checkpoint-manifest-url',args.checkpoint_manifest_url]
    if args.smoke_two_updates:
        sys.argv.append('--smoke-two-updates')
    try:
        return bootstrap.main()
    finally:
        diagnostics(args.pilot_task)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"event": "slim_personal_entry_failed", "error_type": type(exc).__name__}), flush=True)
        raise SystemExit(1)