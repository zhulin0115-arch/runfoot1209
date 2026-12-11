"""Resolve only a byte-verified checkpoint in the documented project mount dir."""
import hashlib
from pathlib import Path

def verified_checkpoint(directory,expected_bytes,expected_sha256):
    directory=Path(directory)
    if not directory.is_dir():
        raise RuntimeError('Native Flux checkpoint directory was not delivered')
    candidates=[]
    for p in directory.iterdir():
        if len(candidates)>=32:raise RuntimeError('Unexpected checkpoint directory contents')
        candidates.append(p)
    verified=[]
    for path in candidates:
        if path.suffix!='.pt' or path.is_symlink() or not path.is_file():continue
        if path.stat().st_size!=expected_bytes:continue
        payload=path.read_bytes()
        if len(payload)==expected_bytes and hashlib.sha256(payload).hexdigest()==expected_sha256:
            verified.append((path,payload))
    if len(verified)!=1:
        raise RuntimeError('Checkpoint mount must contain exactly one size/SHA256-verified model')
    return verified[0]