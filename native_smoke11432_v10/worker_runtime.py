"""CPU-testable worker lifecycle. No simulator, model, credentials or remote APIs."""
import hashlib,json,os,signal,subprocess,sys,threading,time,traceback
from pathlib import Path

def atomic_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.pending')
    with temporary.open('w') as stream:
        json.dump(value,stream,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

def emit(event,**fields):
    print(json.dumps({'event':event,'time_unix':time.time(),**fields}),flush=True)

class WorkerSession:
    def __init__(self,out):
        self.out=Path(out);self.app=None;self.phase='startup';self.case=None
    def emit(self,name,**fields):emit(name,phase=self.phase,case=self.case,**fields)
    def set_phase(self,phase,case=None):
        self.phase=phase
        if case is not None:self.case=case
        self.emit('worker_phase')
    def close_app(self,where):
        from shutdown_diagnostics import capture_shutdown
        self.set_phase('shutdown_diagnostics')
        context=capture_shutdown(self.app)
        atomic_json(self.out/'shutdown-context.json',context)
        self.emit('shutdown_context',**context)
        self.set_phase('app_close_enter')
        atomic_json(self.out/'shutdown-entered.json',{
            'where':where,'case':self.case,'time_unix':time.time()})
        # Do not change shutdown flags or catch/normalize SystemExit here.
        self.app.close()
        self.set_phase('app_close_returned')
        atomic_json(self.out/'shutdown-returned.json',{
            'where':where,'case':self.case,'time_unix':time.time()})
    def fail(self,exc,where):
        text=''.join(traceback.format_exception(type(exc),exc,exc.__traceback__))
        record={'event':'worker_failed','phase':self.phase,'case':self.case,
            'where':where,'exception_type':type(exc).__name__,'traceback':text,'complete':False}
        # Persist and flush BEFORE closing the simulator, which may terminate Python.
        target='failure.json' if not (self.out/'failure.json').exists() else 'secondary-failure.json'
        atomic_json(self.out/target,record)
        print(text,file=sys.stderr,flush=True);emit('worker_failed',**{k:v for k,v in record.items() if k not in ('event','traceback')})
    def run(self,function):
        try:
            function()
            if not (self.out/'completion.json').is_file():
                raise RuntimeError('Worker body returned without a completion receipt')
        except BaseException as exc:
            self.fail(exc,'worker_body')
            if self.app is not None:
                try:self.close_app('close_after_failure')
                except BaseException as close_error:self.fail(close_error,'close_after_failure')
            return 1
        # A completion file alone is insufficient: shutdown must return normally too.
        if self.app is not None:
            try:self.close_app('normal_shutdown')
            except BaseException as exc:
                self.fail(exc,'normal_shutdown');return 1
        self.set_phase('exit_receipt_write')
        atomic_json(self.out/'exit-ready.json',{'normal_exit':True,'ppo_updates':0})
        self.emit('worker_normal_exit');return 0

def validate_completion(out,expected_ids):
    out=Path(out)
    if (out/'failure.json').exists():raise RuntimeError('Worker failure receipt present')
    if not (out/'completion.json').is_file():raise RuntimeError('Worker exited without completion receipt')
    if not (out/'exit-ready.json').is_file():raise RuntimeError('Worker normal shutdown was not confirmed')
    receipt=json.loads((out/'completion.json').read_text())
    exit_receipt=json.loads((out/'exit-ready.json').read_text())
    if exit_receipt!={'normal_exit':True,'ppo_updates':0}:raise RuntimeError('Invalid normal-exit receipt')
    if (receipt.get('complete') is not True or receipt.get('cases')!=len(expected_ids)
        or receipt.get('ppo_updates')!=0 or receipt.get('checkpoint_unchanged') is not True
        or receipt.get('retained_iteration')!=11432 or receipt.get('candidate_promoted') is not False):
        raise RuntimeError('Invalid frozen evaluation receipt')
    summaries=json.loads((out/'case-summaries.json').read_text())
    if [row.get('id') for row in summaries]!=list(expected_ids) or any(row.get('valid') is not True for row in summaries):
        raise RuntimeError('Missing, reordered or invalid case summaries')
    files=receipt.get('case_files',[])
    if [row.get('id') for row in files]!=list(expected_ids):raise RuntimeError('Incomplete result-file inventory')
    for row in files:
        if row.get('name')!=row['id']+'.pt':raise RuntimeError('Invalid result filename')
        path=out/row['name']
        if path.is_symlink() or not path.is_file():raise RuntimeError('Missing or unsafe result file')
        data=path.read_bytes()
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise RuntimeError('Result-file checksum mismatch')
    return receipt

def run_worker(command,cwd,out,deadline,expected_ids,console=None):
    """One owned subprocess, mirrored stdout+stderr, absolute timeout, no retries."""
    out=Path(out);console=sys.stdout if console is None else console
    child=None;reader=None;mirror_errors=[]
    def mirror(pipe,log):
        try:
            import codecs
            decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
            while True:
                block=pipe.read1(8192)
                if not block:break
                log.write(block);log.flush()
                text=decoder.decode(block)
                console.write(text);console.flush()
            console.write(decoder.decode(b'',final=True));console.flush()
        except BaseException as exc:mirror_errors.append(type(exc).__name__)
        finally:pipe.close()
    try:
        if deadline<=time.time():raise TimeoutError('No worker budget remains')
        with (out/'worker.log').open('xb') as log:
            child=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
            emit('worker_process_started',deadline_unix=deadline)
            reader=threading.Thread(target=mirror,args=(child.stdout,log),daemon=True);reader.start()
            code=child.wait(timeout=max(.01,deadline-time.time()))
            reader.join(timeout=max(.01,min(5,deadline-time.time())))
            if reader.is_alive():raise RuntimeError('Worker output pipe did not close')
            if mirror_errors:raise RuntimeError('Worker log mirror failed')
        process_exit={'returncode':code,'completion_present':(out/'completion.json').is_file(),
            'exit_ready_present':(out/'exit-ready.json').is_file(),
            'shutdown_entered_present':(out/'shutdown-entered.json').is_file(),
            'shutdown_returned_present':(out/'shutdown-returned.json').is_file()}
        atomic_json(out/'process-exit.json',process_exit)
        emit('worker_process_exited',**process_exit)
        if code!=0:raise RuntimeError('Worker nonzero exit: '+str(code))
        receipt=validate_completion(out,expected_ids)
        emit('frozen_heading_evaluation_complete',**receipt);return receipt
    except BaseException as exc:
        record={'event':'parent_failed','exception_type':type(exc).__name__,
            'message':str(exc),'complete':False,'automatic_retries':0}
        atomic_json(out/'parent-failure.json',record);emit('parent_failed',**{k:v for k,v in record.items() if k!='event'})
        raise
    finally:
        if child is not None:
            # Only the process group created by this function is addressed.
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            if child.poll() is None:child.wait(timeout=5)
        if reader is not None and reader.is_alive():reader.join(timeout=2)