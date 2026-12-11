"""Local, unverified native-collection candidate; not a delivery guarantee.

Keep generated outputs in the repository logs tree, as in the working example.
Keep byte-verified extracted inputs outside that tree to avoid registering the
baseline as a new result. Local saves still require platform download acceptance.
"""
import argparse,hashlib,json,os,re,signal,subprocess,sys,tarfile,time
from pathlib import Path
from speed_curriculum import RESUME_SHA256, RESUME_BYTES
from resume_input import verified_checkpoint
from runtime_diagnostics import (RuntimeDiagnostics, LogMirror, WorkerInterrupted,
    enable_fault_diagnostics, install_worker_signal_handlers,
    restore_worker_signal_handlers, child_exit_details)

ROOT=Path(__file__).resolve().parents[1]
INPUT=Path('/personal/pilot-inputs.tar.gz')
OUTPUT_ROOT=ROOT/'logs'/'speed-evaluation11432'
INPUT_CACHE_ROOT=Path('/personal/feet10500-inputs')
ARCHIVE_SHA='3c17260db38b9895f5fdc1fd2ecd17b8cb2937e120b1e3d2176a915b7221e72b'
CHECKPOINT_SHA='0b3857ecd95a59e720b56645081dbcf2e023fbf3ce977c80cdd6e63492893b5a'
START=time.time();DEADLINE=START+1200

def emit_event(name,out=None,**kw):
    """Stdout comes first, even when the selected mount cannot be read/written."""
    record={'event':name,'elapsed_s':round(time.time()-START,2),**kw}
    text=json.dumps(record)
    print(text,flush=True)
    if out is not None:
        try:
            with (out/'bootstrap-events.jsonl').open('a') as f: f.write(text+'\n')
        except OSError as exc:
            # Do not expose arbitrary exception messages, environment or credentials.
            print(json.dumps({'event':'diagnostic_write_failed','error_type':type(exc).__name__}),flush=True)

def unpack_verified(archive,destination):
    if archive.stat().st_size!=72073778 or hashlib.sha256(archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise RuntimeError('Input archive size/SHA256 mismatch')
    destination.mkdir(exist_ok=False)
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)>1000 or sum(m.size for m in members)>1024**3:
            raise RuntimeError('Input expansion cap')
        if len({m.name for m in members})!=len(members): raise RuntimeError('Duplicate members')
        for member in members:
            path=Path(member.name)
            if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk() or not(member.isfile() or member.isdir()):
                raise RuntimeError('Unsafe archive member')
        tar.extractall(destination,members=members)
    internal=json.loads((destination/'manifest.json').read_text())['sha256']
    if {str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}!=set(internal)|{'manifest.json'}:
        raise RuntimeError('Input manifest member mismatch')
    for name,digest in internal.items():
        if Path(name).is_absolute() or '..' in Path(name).parts: raise RuntimeError('Unsafe manifest path')
        if hashlib.sha256((destination/name).read_bytes()).hexdigest()!=digest: raise RuntimeError('Input member SHA256 mismatch')
    if hashlib.sha256((destination/'model_10500.pt').read_bytes()).hexdigest()!=CHECKPOINT_SHA:
        raise RuntimeError('Untrusted original checkpoint')
    return len(internal)

def main():
    emit_event('bootstrap_python_entered',executable=sys.executable,
               python_version=sys.version.split()[0],source_root=str(ROOT),cwd=str(Path.cwd()))
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-commit',required=True)
    parser.add_argument('--task-id',required=True)
    parser.add_argument('--num-envs',type=int,choices=[4096],default=4096)
    parser.add_argument('--smoke-two-updates',action='store_true')
    a=parser.parse_args()
    if a.smoke_two_updates:raise RuntimeError('Evaluation-only entry does not support training smoke')
    worker_seconds=1200
    worker_deadline=START+worker_seconds
    if not re.fullmatch(r'TASK_\d{8}_\d+',a.task_id): raise RuntimeError('Invalid task identity')
    if not re.fullmatch(r'[0-9a-f]{40}',a.expected_commit): raise RuntimeError('Invalid source identity')
    out=None;phase='input_access'
    def event(name,**kw):
        emit_event(name,out=out,**kw)
    def status(**kw):
        if out is None: return
        with (out/'worker-status.json').open('w') as f:
            json.dump({'task_id':a.task_id,'num_envs':a.num_envs,'gpu_count':1,'worker_hard_seconds':worker_seconds,
                       'elapsed_s':round(time.time()-START,2),**kw},f,indent=2)
    child=None;success=False
    diagnostics=RuntimeDiagnostics(event)
    enable_fault_diagnostics(event)
    previous_signal_handlers=install_worker_signal_handlers(event)
    def hard_stop(signum,frame):
        if child is not None and child.poll() is None: os.killpg(child.pid,signal.SIGKILL)
        status(success=False,stage='worker_hard_deadline')
        event('worker_hard_deadline');os._exit(124)
    signal.signal(signal.SIGALRM,hard_stop);signal.alarm(worker_seconds)
    try:
        event('personal_input_check',input=str(INPUT))
        if not INPUT.is_file(): raise RuntimeError('Selected /personal input is not accessible')
        phase='output_creation'
        candidate=(ROOT/'logs'/'training_smoke' if a.smoke_two_updates else OUTPUT_ROOT)/a.task_id
        candidate.mkdir(mode=0o700,parents=True,exist_ok=False)
        out=candidate
        status(success=False,stage='preflight')
        event('personal_entry_started',input=str(INPUT),output=str(out),num_envs=a.num_envs)
        phase='source_verification'
        event('source_verification_started')
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,timeout=10,stderr=subprocess.DEVNULL).strip()
        if revision!=a.expected_commit: raise RuntimeError('Source revision mismatch')
        event('source_verified',revision=revision)
        phase='input_verification'
        event('input_verification_started')
        inputs=INPUT_CACHE_ROOT/a.task_id
        inputs.parent.mkdir(parents=True,exist_ok=True)
        count=unpack_verified(INPUT,inputs)
        # Flux's native resume workflow places the selected checkpoint here.
        # No signed URL or additional service credential reaches this script.
        resume_directory=ROOT/'evaluation11432'
        event('resume_directory_check',directory=str(resume_directory),exists=resume_directory.is_dir())
        candidate_sha='af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'
        resume_source,payload=verified_checkpoint(resume_directory,8183594,candidate_sha)
        resume=inputs/'model_11432.pt'
        with resume.open('xb') as f:f.write(payload)
        event('resume_checkpoint_verified',sha256=candidate_sha,bytes=len(payload),iteration=11432)
        baseline=Path('/personal/feet10500-inputs/TASK_20261211_207/model_11000.pt')
        if baseline.is_symlink() or not baseline.is_file() or baseline.stat().st_size!=RESUME_BYTES:
            raise RuntimeError('Verified baseline cache unavailable; abort before simulator launch')
        baseline_bytes=baseline.read_bytes()
        if hashlib.sha256(baseline_bytes).hexdigest()!=RESUME_SHA256:
            raise RuntimeError('Paired baseline checkpoint SHA256 mismatch')
        with (inputs/'model_11000.pt').open('xb') as f:f.write(baseline_bytes)
        event('baseline_checkpoint_verified',sha256=RESUME_SHA256,bytes=len(baseline_bytes),iteration=11000)
        assets=ROOT/'humanoid-description'
        if assets.exists() or assets.is_symlink(): raise RuntimeError('Unexpected existing robot assets')
        assets.symlink_to(inputs/'humanoid-description',target_is_directory=True)
        event('data_verified',files=count,sha256=ARCHIVE_SHA,checkpoint_sha256=CHECKPOINT_SHA)
        phase='child_launch'
        if not sys.executable: raise RuntimeError('Current Python interpreter is unavailable')
        launcher=sys.executable
        event('training_python_selected',launcher=launcher,selection='current_interpreter')
        env=os.environ.copy()
        env.update(PYTHONUNBUFFERED='1',WANDB_MODE='disabled',ACCEPT_EULA='Y',PRIVACY_CONSENT='N')
        env['PYTHONPATH']=os.pathsep.join([str(ROOT/'source/limx_rl_forge'),str(ROOT/'rsl_rl_lib'),str(ROOT/'flux'),env.get('PYTHONPATH','')])
        command=[launcher,'-u',str(ROOT/'flux/evaluation_worker.py'),'--input-dir',str(inputs),'--output-dir',str(out),
                 '--worker-deadline',str(worker_deadline),'--num-envs',str(a.num_envs),'--headless','--device','cuda:0']
        if a.smoke_two_updates:
            command.append('--smoke-two-updates')
        log=out/'worker.log';ready=False
        log_mirror=LogMirror(log,event)
        def mirror(final=False):
            nonlocal ready
            ready=log_mirror.poll(final=final) or ready
        status(success=False,stage='initializing_simulator')
        event('evaluation_child_starting',num_envs=a.num_envs,device='cuda:0',training_updates=0)
        with log.open('x') as f:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            phase='child_execution'
            while child.poll() is None:
                mirror();now=time.time()
                diagnostics.heartbeat('child_execution',checkpoint_loaded=ready,child_running=True)
                if now>worker_deadline-120 or (not ready and now>START+600):
                    event('child_watchdog',stage='worker_reserve' if ready else 'initialization_timeout')
                    os.killpg(child.pid,signal.SIGTERM)
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
                    break
                time.sleep(2)
            mirror(final=True)
        event('child_exit_observed',**child_exit_details(child.returncode))
        success=child.returncode==0 and (out/'completion.json').is_file()
        if hashlib.sha256(INPUT.read_bytes()).hexdigest()!=ARCHIVE_SHA: raise RuntimeError('Original input changed')
        status(success=success,stage='completed' if success else 'child_failed',child_exit_code=child.returncode,revision=revision)
        event('evaluation_process_exited',exit_code=child.returncode,success=success,training_updates=0)
    except (Exception,WorkerInterrupted) as exc:
        if child is not None and child.poll() is None: os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
        if child is not None and child.returncode is not None:
            event('child_exit_observed',observation='exception_cleanup',**child_exit_details(child.returncode))
        # Only our own narrow error message, not arbitrary environment/SDK dumps.
        message=str(exc) if isinstance(exc,RuntimeError) else 'See local worker.log; '+type(exc).__name__
        event('bootstrap_failed',failed_phase=phase,error_type=type(exc).__name__,message=message)
        if out is not None:
            try:
                with (out/'bootstrap-error.json').open('w') as f:
                    json.dump({'error_type':type(exc).__name__,'message':message,'failed_phase':phase},f)
                status(success=False,stage='bootstrap_failed',failed_phase=phase,error_type=type(exc).__name__)
            except OSError as write_exc:
                event('diagnostic_write_failed',error_type=type(write_exc).__name__)
    finally:
        signal.alarm(0)
        restore_worker_signal_handlers(previous_signal_handlers)
        event('output_files_closed',output=str(out) if out is not None else None,platform_writeback_verified=False)
    return 0 if success else 1

if __name__=='__main__': raise SystemExit(main())
