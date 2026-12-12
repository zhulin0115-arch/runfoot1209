"""Validate and materialize two checkpoints from a hash-pinned local archive.

No network calls, package installation, training, or cross-task cache lookup.
"""
import hashlib,io,json,tarfile
from pathlib import Path

BUNDLE_NAME='paired-checkpoints-11000-11432.tar.gz'
BUNDLE_BYTES=15213582
BUNDLE_SHA256='57b11d844ef3d4dfed85d54cfb2b47c45c930448526fcbf31d2d0a8921e013ed'
EXPECTED={
    'model_11000.pt':{'bytes':8183594,'iteration':11000,'sha256':'eecb0ccaefeaf52c73f81f5f846c6db518cc6f3b5482fd15c7c4e2a597569526'},
    'model_11432.pt':{'bytes':8183594,'iteration':11432,'sha256':'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'},
}

def read_verified_bundle(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise RuntimeError('Offline paired-checkpoint archive missing from selected mount')
    if path.stat().st_size!=BUNDLE_BYTES:raise RuntimeError('Offline archive size mismatch')
    digest=hashlib.sha256();chunks=[];size=0
    with path.open('rb') as stream:
        while True:
            chunk=stream.read(1024*1024)
            if not chunk:break
            size+=len(chunk)
            if size>BUNDLE_BYTES:raise RuntimeError('Offline archive expanded while reading')
            digest.update(chunk);chunks.append(chunk)
    payload=b''.join(chunks)
    if size!=BUNDLE_BYTES or digest.hexdigest()!=BUNDLE_SHA256:
        raise RuntimeError('Offline archive SHA256 mismatch')
    return payload

def validated_members(payload):
    """Inspect bytes only; never call tar.extract/extractall."""
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as archive:
        members=archive.getmembers()
        names=[m.name for m in members]
        if len(names)!=3 or set(names)!=set(EXPECTED)|{'manifest.json'}:
            raise RuntimeError('Unexpected or duplicate offline archive members')
        for m in members:
            if not m.isfile() or m.issym() or m.islnk():raise RuntimeError('Unsafe offline archive member type')
            limit=8192 if m.name=='manifest.json' else EXPECTED[m.name]['bytes']
            if m.size<0 or m.size>limit:raise RuntimeError('Offline archive member size limit')
        manifest=json.load(archive.extractfile('manifest.json'))
        if manifest!=EXPECTED:raise RuntimeError('Offline checkpoint manifest mismatch')
        result={}
        for name,expected in EXPECTED.items():
            data=archive.extractfile(name).read(expected['bytes']+1)
            if len(data)!=expected['bytes'] or hashlib.sha256(data).hexdigest()!=expected['sha256']:
                raise RuntimeError('Offline checkpoint size/SHA256 mismatch')
            result[name]=data
    return result

def deliver_offline_checkpoints(archive,destination,event=lambda *a,**kw:None):
    destination=Path(destination)
    if destination.is_symlink() or not destination.is_dir():raise RuntimeError('Offline input destination unavailable')
    for name in EXPECTED:
        p=destination/name
        if p.exists() or p.is_symlink():raise RuntimeError('Refuse to overwrite checkpoint input')
    event('offline_checkpoint_archive_check',archive_name=BUNDLE_NAME)
    payload=read_verified_bundle(archive)
    data=validated_members(payload)
    # Both policy payloads are validated before materializing either one.
    for name,content in data.items():
        with (destination/name).open('xb') as f:f.write(content)
        event('explicit_checkpoint_verified',**EXPECTED[name])
    event('offline_checkpoint_bundle_verified',bytes=len(payload),sha256=BUNDLE_SHA256)
    return {expected['iteration']:str(destination/name) for name,expected in EXPECTED.items()}