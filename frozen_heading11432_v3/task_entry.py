"""Packaged evaluation entry. --validate-only is strictly CPU/source validation.

Normal execution requires explicit GPU switch, task identity, pinned local inputs
and a submission-relative absolute deadline. None of these grants authorization.
No Flux/GitHub API clients, remote downloads, retries or training in this entry.
"""
import argparse,ast,hashlib,json,math,os,re,signal,subprocess,sys,time
from pathlib import Path


def verify_package(root):
    from case_plan import validate_plan
    manifest=json.loads((root/'package-manifest.json').read_text())
    actual={p.relative_to(root).as_posix() for p in root.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.name!='package-manifest.json'}
    if actual!=set(manifest):raise ValueError('Package file inventory mismatch')
    for name,expected in manifest.items():
        p=root/name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected['sha256']:
            raise ValueError('Package source checksum mismatch')
        if p.suffix=='.py':ast.parse(p.read_text(),filename=name)
    plan=json.loads((root/'task-plan.json').read_text());validate_plan(plan['cases'])
    return {'package_verified':True,'files':len(manifest),'cases':len(plan['cases']),
            'gpu_execution_attempted':False,'native_compatibility_validated':False}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--task-id');p.add_argument('--input-archive',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--output-dir',type=Path)
    p.add_argument('--deadline-unix',type=float)
    a=p.parse_args();root=Path(__file__).resolve().parent
    result=verify_package(root)
    if a.validate_only:
        if a.execute_gpu:raise ValueError('Mutually exclusive CPU/GPU modes')
        print(json.dumps(result));return
    if not a.execute_gpu or not all((a.task_id,a.input_archive,a.checkpoint,a.output_dir,a.deadline_unix)):
        raise ValueError('Explicit GPU execution and complete bounded task inputs required')
    if not re.fullmatch(r'TASK_\d{8}_\d+',a.task_id):raise ValueError('Invalid task identity')
    now=time.time()
    if not math.isfinite(a.deadline_unix) or not 240<a.deadline_unix-now<=1800:
        raise ValueError('Need submission-relative deadline within the proposed 30min cap')
    from case_plan import CHECKPOINT_SHA
    if a.checkpoint.is_symlink() or hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:
        raise ValueError('Pinned 11432 input mismatch')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    child=None
    def stop(*unused):
        if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
        raise TimeoutError('Absolute task deadline reached; no retry')
    signal.signal(signal.SIGALRM,stop);signal.alarm(max(1,int(a.deadline_unix-time.time())))
    try:
        from staged_input_verification import InputProgress,unpack_original
        progress=InputProgress(lambda event,**kw:print(json.dumps({'event':event,**kw}),flush=True))
        # Keep original inputs/checkpoint outside logs so platform result scanning
        # cannot mis-register the old baseline as a newly produced model.
        inputs=a.input_archive.resolve().parent/'frozen-heading-inputs'/a.task_id
        inputs.parent.mkdir(parents=True,exist_ok=True)
        unpack_original(a.input_archive,inputs,progress,
            '3c17260db38b9895f5fdc1fd2ecd17b8cb2937e120b1e3d2176a915b7221e72b',
            '0b3857ecd95a59e720b56645081dbcf2e023fbf3ce977c80cdd6e63492893b5a')
        command=[sys.executable,'-u',str(root/'frozen_worker.py'),'--input-dir',str(inputs.resolve()),
            '--checkpoint',str(a.checkpoint.resolve()),'--output-dir',str(a.output_dir.resolve()),
            '--deadline-unix',str(a.deadline_unix),'--headless','--device','cuda:0']
        (a.output_dir/'task-identity.json').write_text(json.dumps({'task_id':a.task_id,
            'deadline_unix':a.deadline_unix,'ppo_updates':0,'automatic_retries':0}))
        with (a.output_dir/'worker.log').open('x') as log:
            child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            code=child.wait(timeout=max(1,a.deadline_unix-time.time()-30))
        if code!=0:raise RuntimeError('Evaluation worker failed; inspect worker.log; no retry')
        receipt=json.loads((a.output_dir/'completion.json').read_text())
        if receipt.get('cases')!=6 or receipt.get('ppo_updates')!=0 or not receipt.get('complete'):
            raise RuntimeError('Incomplete evaluation receipt')
        print(json.dumps(receipt),flush=True)
    finally:
        signal.alarm(0)
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)


if __name__=='__main__':main()