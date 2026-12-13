"""Standalone approved four-update validation. Cannot route to formal worker."""
import argparse
import math
from pathlib import Path
import re
import sys
import time

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot-task',required=True)
    parser.add_argument('--source-revision',required=True)
    parser.add_argument('--hard-deadline-unix',required=True,type=float)
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if not re.fullmatch(r'TASK_\d{8}_\d+',a.pilot_task):raise RuntimeError('Invalid task identity')
    if not re.fullmatch(r'[0-9a-f]{40}',a.source_revision):raise RuntimeError('Invalid source revision')
    if not math.isfinite(a.hard_deadline_unix) or not 0<a.hard_deadline_unix-time.time()<=1201:
        raise RuntimeError('Invalid or expired authorized deadline')
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root/'flux'))
    import diagnostic_bootstrap
    sys.argv=[str(root/'flux/diagnostic_bootstrap.py'),'--task-id',a.pilot_task,
              '--expected-commit',a.source_revision,'--hard-deadline-unix',str(a.hard_deadline_unix),'--num-envs','4096']
    return diagnostic_bootstrap.main()

if __name__=='__main__':
    raise SystemExit(main())