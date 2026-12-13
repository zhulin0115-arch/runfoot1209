"""Bounded local input hashing/extraction with flushed stage telemetry."""
import hashlib,json,shutil,tarfile,threading,time
from pathlib import Path

CHUNK_BYTES=1024*1024

class InputProgress:
    def __init__(self,event,interval=10):
        self.event=event;self.interval=interval;self.stage='not_started';self.last_completed='none'
        self.stopped=threading.Event();self.thread=None
    def start(self):
        self.thread=threading.Thread(target=self._heartbeat,daemon=True);self.thread.start()
        return self
    def _heartbeat(self):
        while not self.stopped.wait(self.interval):
            self.event('input_stage_heartbeat',stage=self.stage,last_completed_stage=self.last_completed)
    def begin(self,stage,**fields):
        self.stage=stage
        self.event('input_stage_started',stage=stage,last_completed_stage=self.last_completed,**fields)
    def advance(self,**fields):
        self.event('input_stage_progress',stage=self.stage,last_completed_stage=self.last_completed,**fields)
    def complete(self,**fields):
        self.last_completed=self.stage
        self.event('input_stage_completed',stage=self.stage,last_completed_stage=self.last_completed,**fields)
    def close(self):
        self.stopped.set()
        if self.thread is not None:self.thread.join(timeout=1)

def sha256_file(path,progress=None):
    digest=hashlib.sha256();total=0;next_report=32*CHUNK_BYTES
    with Path(path).open('rb') as stream:
        while True:
            chunk=stream.read(CHUNK_BYTES)
            if not chunk:break
            digest.update(chunk);total+=len(chunk)
            if progress is not None and total>=next_report:
                progress.advance(bytes_hashed=total);next_report=total+32*CHUNK_BYTES
    return digest.hexdigest(),total

def verify_file(path,expected_bytes,expected_sha256,progress,stage):
    progress.begin(stage,expected_bytes=expected_bytes)
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=expected_bytes:
        raise RuntimeError('Pinned input file size/type mismatch at '+stage)
    actual,size=sha256_file(path,progress)
    if size!=expected_bytes or actual!=expected_sha256:
        raise RuntimeError('Pinned input file SHA256 mismatch at '+stage)
    progress.complete(bytes_verified=size,sha256=actual)
    return actual

def unpack_original(archive,destination,progress,archive_sha,checkpoint_sha):
    archive=Path(archive);destination=Path(destination)
    verify_file(archive,72073778,archive_sha,progress,'original_archive_hash')
    progress.begin('original_archive_members')
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)>1000 or sum(m.size for m in members)>1024**3:
            raise RuntimeError('Input expansion cap')
        if len({m.name for m in members})!=len(members):raise RuntimeError('Duplicate archive members')
        for member in members:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not name.parts or member.issym() or member.islnk() or not(member.isfile() or member.isdir()):
                raise RuntimeError('Unsafe archive member')
    progress.complete(members=len(members),uncompressed_bytes=sum(m.size for m in members))
    progress.begin('original_destination_create')
    destination.mkdir(exist_ok=False)
    progress.complete()
    progress.begin('original_archive_extract')
    with tarfile.open(archive,'r|gz') as tar:
        count=0
        for member in tar:
            if count>=len(members) or (member.name,member.size,member.type)!=(members[count].name,members[count].size,members[count].type):
                raise RuntimeError('Archive changed during extraction')
            count+=1
            progress.advance(member_index=count,member_name=member.name,member_bytes=member.size)
            target=destination/member.name
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,target.open('xb') as dst:
                shutil.copyfileobj(src,dst,length=CHUNK_BYTES)
            if target.stat().st_size!=member.size:raise RuntimeError('Incomplete extracted member')
        if count!=len(members):raise RuntimeError('Archive member count changed')
    progress.complete(members=count)
    progress.begin('original_manifest_load')
    internal=json.loads((destination/'manifest.json').read_text())['sha256']
    if {str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}!=set(internal)|{'manifest.json'}:
        raise RuntimeError('Input manifest member mismatch')
    progress.complete(files=len(internal))
    progress.begin('original_member_hashes')
    for index,(name,expected) in enumerate(internal.items(),1):
        if Path(name).is_absolute() or '..' in Path(name).parts:raise RuntimeError('Unsafe manifest path')
        progress.advance(member_index=index,member_name=name)
        actual,_=sha256_file(destination/name)
        if actual!=expected:raise RuntimeError('Input member SHA256 mismatch')
    progress.complete(files=len(internal))
    progress.begin('original_checkpoint_hash')
    actual,size=sha256_file(destination/'model_10500.pt')
    if actual!=checkpoint_sha:raise RuntimeError('Untrusted original checkpoint')
    progress.complete(bytes_verified=size)
    return len(internal)