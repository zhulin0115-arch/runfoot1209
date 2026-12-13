"""One native AppLauncher per child. Sequential, no retries, shared deadline."""
import hashlib,json,time
from pathlib import Path
from case_plan import CHECKPOINT_SHA
from worker_runtime import run_worker,validate_completion,atomic_json

def run_isolated_smoke_cases(*,command,root,out,deadline,checkpoint,case_ids,run_child=None):
    out=Path(out);checkpoint=Path(checkpoint)
    if tuple(case_ids)!=('smoke_P','smoke_slew'):
        raise RuntimeError('Require both ordered smoke cases')
    if '--case-id' in command or command.count('--output-dir')!=1:
        raise RuntimeError('Unsafe shared-worker command')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:
        raise RuntimeError('Original checkpoint hash required')
    run_child=run_worker if run_child is None else run_child
    base=list(command);output_index=base.index('--output-dir')+1
    files=[];summaries=[];children=[]
    for case_id in case_ids:
        if time.time()>deadline-30:raise TimeoutError('Insufficient isolated-worker budget')
        child_out=out/'cases'/case_id
        child_out.mkdir(parents=True,exist_ok=False)
        child_command=list(base);child_command[output_index]=str(child_out.resolve())
        child_command+=['--case-id',case_id]
        # Exactly one call; a failure prevents the next child. Never retry.
        run_child(child_command,root,child_out,deadline,[case_id])
        receipt=validate_completion(child_out,[case_id])
        if receipt.get('smoke_only') is not True:raise RuntimeError('Child is not a smoke')
        row=receipt['case_files'][0]
        data=(child_out/row['name']).read_bytes()
        with (out/row['name']).open('xb') as f:f.write(data)
        if hashlib.sha256((out/row['name']).read_bytes()).hexdigest()!=row['sha256']:
            raise RuntimeError('Aggregate result-file readback mismatch')
        files.append(row)
        summaries.extend(json.loads((child_out/'case-summaries.json').read_text()))
        children.append({'id':case_id,'normal_shutdown_verified':True,'cases':1})
    if time.time()>=deadline:raise TimeoutError('Aggregate deadline exceeded')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:
        raise RuntimeError('Original checkpoint changed')
    atomic_json(out/'case-summaries.json',summaries)
    atomic_json(out/'completion.json',{'complete':True,'cases':2,'ppo_updates':0,
        'smoke_only':True,'checkpoint_unchanged':True,'candidate_promoted':False,
        'retained_iteration':11432,'case_files':files,'isolated_workers':children})
    # Both children already passed strict exit-ready validation. No simulator
    # exists in this parent; this receipt covers successful aggregation only.
    atomic_json(out/'exit-ready.json',{'normal_exit':True,'ppo_updates':0})
    return validate_completion(out,list(case_ids))