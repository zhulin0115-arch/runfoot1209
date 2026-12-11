"""Credential-free, bounded download of two hash-pinned artifact inputs."""
import hashlib,json,re,time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler

EXPECTED={11000:'eecb0ccaefeaf52c73f81f5f846c6db518cc6f3b5482fd15c7c4e2a597569526',
          11432:'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'}
SIZE=8183594
MANIFEST_SHA='2b765802655a765672000b560edba0b2275912fc505ebcb2d9137118326d2db0'

def load_manifest(url):
    u=urlsplit(url)
    if u.scheme!='https' or u.hostname!='api.wandb.ai' or u.query or u.username or not u.path.startswith('/artifactsV2/'):
        raise RuntimeError('Untrusted input manifest URL')
    payload=fetch_bytes(url,max_bytes=8192)
    if hashlib.sha256(payload).hexdigest()!=MANIFEST_SHA:raise RuntimeError('Input manifest SHA256 mismatch')
    return validate_manifest(json.loads(payload))

def validate_manifest(manifest):
    if set(manifest.get('checkpoints',{}))!={'11000','11432'}:raise RuntimeError('Exactly two pinned policy inputs required')
    for iteration,digest in EXPECTED.items():
        item=manifest['checkpoints'][str(iteration)];u=urlsplit(item['url'])
        if (item.get('name')!=f'model_{iteration}.pt' or item.get('bytes')!=SIZE or item.get('sha256')!=digest
            or u.scheme!='https' or u.hostname!='api.wandb.ai' or u.username or u.password or u.query or u.fragment
            or not u.path.startswith('/artifactsV2/')):
            raise RuntimeError('Untrusted evaluation input manifest')
    return manifest

class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        u=urlsplit(newurl)
        if u.scheme!='https' or u.hostname not in ('api.wandb.ai','storage.googleapis.com'):
            raise RuntimeError('Untrusted artifact redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def fetch_bytes(url,max_bytes=SIZE):
    deadline=time.monotonic()+90
    try:
        opener=build_opener(SafeRedirect())
        with opener.open(Request(url,headers={'Accept':'application/octet-stream'}),timeout=25) as response:
            if response.status!=200:raise RuntimeError('Checkpoint download was not successful')
            parts=[];total=0
            while True:
                part=response.read(262144)
                if not part:break
                total+=len(part)
                if total>max_bytes or time.monotonic()>deadline:raise RuntimeError('Checkpoint transfer limit exceeded')
                parts.append(part)
        return b''.join(parts)
    except Exception:
        # Never leak storage redirect query strings through exception text.
        raise RuntimeError('Explicit checkpoint download unavailable; no simulator launched') from None

def deliver_checkpoints(manifest,destination,event=lambda *a,**kw:None,fetch=fetch_bytes):
    validate_manifest(manifest);destination=Path(destination)
    if not destination.is_dir():raise RuntimeError('Input destination must already exist')
    validated={}
    for it,digest in EXPECTED.items():
        item=manifest['checkpoints'][str(it)];path=destination/item['name']
        if path.exists() or path.is_symlink():raise RuntimeError('Refuse to overwrite policy input')
        event('checkpoint_download_started',iteration=it)
        data=fetch(item['url'])
        if len(data)!=SIZE or hashlib.sha256(data).hexdigest()!=digest:raise RuntimeError('Explicit checkpoint size/SHA256 mismatch')
        validated[it]=(path,data)
    # Both downloads are verified before either is materialized.
    for it,(path,data) in validated.items():
        with path.open('xb') as f:f.write(data)
        event('explicit_checkpoint_verified',iteration=it,bytes=len(data),sha256=EXPECTED[it])
    return {it:str(path) for it,(path,_) in validated.items()}