"""Flux adapter for the reviewed frozen package; never routes to training."""
import argparse,hashlib,json,math,re,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pilot-task',required=True)
    p.add_argument('--source-revision',required=True)
    p.add_argument('--hard-deadline-unix',required=True,type=float)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not re.fullmatch(r'TASK_\d{8}_\d+',a.pilot_task):raise ValueError('Invalid task identity')
    if not re.fullmatch(r'[0-9a-f]{40}',a.source_revision):raise ValueError('Invalid source revision')
    if not math.isfinite(a.hard_deadline_unix) or not 240<a.hard_deadline_unix-time.time()<=1800:
        raise ValueError('Insufficient or invalid submission-relative budget')
    root=Path(__file__).resolve().parent
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,
        stderr=subprocess.DEVNULL,timeout=10).strip()
    if actual!=a.source_revision:raise RuntimeError('Source commit mismatch')
    checkpoints=[f for f in (root/'evaluation11432').rglob('*.pt')
        if not f.is_symlink() and f.is_file() and f.stat().st_size==8183594
        and hashlib.sha256(f.read_bytes()).hexdigest()==
        'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937']
    if len(checkpoints)!=1:raise RuntimeError('Need exactly one verified native 11432 input')
    package=root/'frozen_heading11432_v3'
    sys.path.insert(0,str(package))
    import task_entry
    print(json.dumps({'event':'frozen_heading_entry_verified','task_id':a.pilot_task,
        'source_commit':actual,'deadline_unix':a.hard_deadline_unix,'ppo_updates':0}),flush=True)
    sys.argv=[str(package/'task_entry.py'),'--execute-gpu','--task-id',a.pilot_task,
        '--input-archive','/personal/pilot-inputs.tar.gz','--checkpoint',str(checkpoints[0]),
        '--output-dir',str(root/'logs/frozen-heading11432'/a.pilot_task),
        '--deadline-unix',str(a.hard_deadline_unix)]
    return task_entry.main()

if __name__=='__main__':main()